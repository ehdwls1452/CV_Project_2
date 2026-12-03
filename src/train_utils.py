"""train_utils.py — 03_modeling 공통 학습·평가 코드"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torchvision.models import ResNet18_Weights, resnet18

import fashion_data as fd

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRETRAINED = ResNet18_Weights.IMAGENET1K_V1

DEFAULT_CFG = dict(
    name=None, strategy="scratch", epochs=30, lr=1e-3, optimizer="adamw",
    weight_decay=1e-4, scheduler="cosine", batch_size=64, patience=7, seed=42,
    num_workers=4, pad_color=list(fd.PAD_COLOR), hflip=True, label_smoothing=0.0,
)


# ---------- 모델 ----------
def build_model(strategy, num_classes=5):
    """같은 ResNet18 구조에서 초기 가중치와 학습 범위만 달리한다."""
    model = resnet18(weights=None if strategy == "scratch" else PRETRAINED)
    model.fc = nn.Linear(model.fc.in_features, num_classes)          # 출력층을 5개 클래스로 교체

    trainable = {"scratch": None, "full_ft": None,
                 "feature_extraction": ["fc"], "partial_ft": ["layer4", "fc"]}[strategy]
    if trainable is not None:
        for name, p in model.named_parameters():
            p.requires_grad = any(name.startswith(t) for t in trainable)
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _freeze_frozen_bn(model):
    """학습하지 않는 층의 BatchNorm은 평가 모드로 두어 running 통계도 고정한다."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def make_optimizer(cfg, model):
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, weight_decay=cfg["weight_decay"])
    raise ValueError(cfg["optimizer"])


# ---------- 1 epoch ----------
def run_epoch(model, loader, criterion, optimizer=None, scaler=None, freeze_bn=False):
    """optimizer가 있으면 학습, 없으면 평가. (평균 loss, 정답, 예측)을 반환한다."""
    train = optimizer is not None
    model.train(train)
    if train and freeze_bn:
        _freeze_frozen_bn(model)

    total_loss, n, ys, ps = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu())
            ps.append(out.argmax(1).cpu())
    return total_loss / n, torch.cat(ys).numpy(), torch.cat(ps).numpy()


# ---------- 실험 1개 ----------
def train_experiment(cfg, meta, data_dir, out_root, notify=None, verbose=True):
    cfg = {**DEFAULT_CFG, **cfg}
    out = Path(out_root) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    fd.seed_everything(cfg["seed"])
    loaders = fd.build_dataloaders(meta, data_dir, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                                   seed=cfg["seed"], pad_color=tuple(cfg["pad_color"]), hflip=cfg["hflip"])
    model = build_model(cfg["strategy"]).to(DEVICE)
    total_p, train_p = count_params(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = make_optimizer(cfg, model)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
                 if cfg["scheduler"] == "cosine" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    freeze_bn = cfg["strategy"] in ("feature_extraction", "partial_ft")
    val_paths = loaders["val"].dataset.image_paths

    if verbose:
        print(f"[{cfg['name']}] strategy={cfg['strategy']} | 학습 파라미터 {train_p:,} / 전체 {total_p:,} "
              f"| lr={cfg['lr']} | epochs≤{cfg['epochs']} | patience={cfg['patience']}")

    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_y, tr_p = run_epoch(model, loaders["train"], criterion, optimizer, scaler, freeze_bn)
        t_train = time.time() - t0
        va_loss, va_y, va_p = run_epoch(model, loaders["val"], criterion)
        t_epoch = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()

        row = dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss,
                   train_acc=accuracy_score(tr_y, tr_p), train_f1=f1_score(tr_y, tr_p, average="macro"),
                   val_acc=accuracy_score(va_y, va_p), val_f1=f1_score(va_y, va_p, average="macro"),
                   lr=lr_now, train_sec=t_train, epoch_sec=t_epoch)
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        improved = row["val_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad = row["val_f1"], epoch, 0
            torch.save(model.state_dict(), out / "best.pth")
            pd.DataFrame({"image_path": val_paths, "label": va_y, "pred": va_p}).to_csv(out / "val_preds_best.csv", index=False)
        else:
            bad += 1

        if verbose:
            print(f"  ep {epoch:02d} | train loss {tr_loss:.4f} F1 {row['train_f1']:.4f} | "
                  f"val loss {va_loss:.4f} F1 {row['val_f1']:.4f} acc {row['val_acc']:.4f} | "
                  f"{t_epoch:.1f}s{' ★' if improved else ''}")
        if bad >= cfg["patience"]:
            if verbose:
                print(f"  → Early stopping (val F1 {cfg['patience']} epoch 연속 미개선)")
            break

    hist = pd.DataFrame(history)
    best = hist.loc[hist["epoch"] == best_epoch].iloc[0]
    summary = dict(
        name=cfg["name"], strategy=cfg["strategy"], lr=cfg["lr"], optimizer=cfg["optimizer"],
        weight_decay=cfg["weight_decay"], scheduler=cfg["scheduler"], batch_size=cfg["batch_size"],
        pad_color=cfg["pad_color"], hflip=cfg["hflip"], label_smoothing=cfg["label_smoothing"],
        best_epoch=int(best_epoch), best_val_f1=float(best_f1), best_val_acc=float(best["val_acc"]),
        best_val_loss=float(best["val_loss"]), epochs_run=len(hist), stopped_early=bad >= cfg["patience"],
        avg_epoch_sec=float(hist["epoch_sec"].mean()), total_min=(time.time() - t_start) / 60,
        total_params=total_p, trainable_params=train_p,
        weights=None if cfg["strategy"] == "scratch" else str(PRETRAINED),
        gpu=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu", torch=torch.__version__,
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if notify:
        notify(f"✅ {cfg['name']} | best val F1 {best_f1:.4f} (ep {best_epoch}) | {summary['total_min']:.1f}분")
    del loaders
    return summary


# ---------- 여러 실험 순차 실행 (밤샘용) ----------
def run_queue(cfgs, meta, data_dir, out_root, notify=None, skip_done=True):
    results = []
    for cfg in cfgs:
        done = Path(out_root) / cfg["name"] / "summary.json"
        if skip_done and done.exists():
            print(f"[skip] {cfg['name']} (이미 완료)")
            results.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        try:
            results.append(train_experiment(cfg, meta, data_dir, out_root, notify=notify))
        except Exception as e:                       # 한 실험이 실패해도 다음 실험은 계속
            msg = f"❌ {cfg['name']} 실패: {type(e).__name__}: {e}"
            print(msg)
            if notify:
                notify(msg)
        torch.cuda.empty_cache()
    if notify:
        notify(f"🏁 실험 {len(cfgs)}개 순서 실행 종료")
    return pd.DataFrame(results)


def load_summaries(out_root):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in Path(out_root).glob("*/summary.json")]
    return pd.DataFrame(rows)
