"""STEP 4·5: 학습 실행 (train/val만 사용, test는 읽지 않음).

실행: python -m scripts.train --config configs/<name>.json
      시간 측정·점검용: --epochs 2 --max-batches 20 --out-root <다른 폴더>
산출물: outputs/runs/<run_id>/
  config.json, env.json, train.log, history.csv, metrics.json, val_predictions.csv,
  curves.png, confusion_matrix.png, best.pt (Git 제외)
- best.pt: Val Macro F1이 가장 높은 epoch. early stopping은 하지 않고 정한 epoch를 모두 돕니다.
"""
import argparse
import json
import logging
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from src.data import CLASS_NAMES, load_metadata
from src.dataset import FashionDataset
from src.engine import detailed_metrics, evaluate, train_one_epoch
from src.model import build_model, count_params
from src.transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
BN_CHECK = ("bn1", "layer3.1.bn2", "layer4.1.bn2")  # running_mean 변화 확인용 (고정 층은 불변이어야 함)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loaders(cfg: dict):
    df = load_metadata()  # train/val만
    resize = cfg.get("resize", "pad")  # STEP 8: "square"는 강제 Resize 비교 실험. Train/Val에 같은 방식
    train_ds = FashionDataset(df[df["split"] == "train"], build_transform(True, cfg.get("aug"), resize))
    val_ds = FashionDataset(df[df["split"] == "val"], build_transform(False, resize=resize))
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    nw = cfg["num_workers"]
    common = dict(batch_size=cfg["batch_size"], num_workers=nw, pin_memory=True,
                  persistent_workers=nw > 0, worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, shuffle=True, generator=g, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader, val_ds


def make_optimizer(cfg: dict, model: nn.Module):
    """학습 대상 파라미터만 넣습니다. backbone_lr가 있으면 fc와 backbone을 다른 학습률로 나눕니다(2장 1강 1-3)."""
    if cfg.get("backbone_lr") is not None:
        fc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
        bb = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
        params = [{"params": fc, "lr": cfg["lr"]}, {"params": bb, "lr": cfg["backbone_lr"]}]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    name = cfg["optimizer"].lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg.get("momentum", 0.9),
                               weight_decay=cfg.get("weight_decay", 0.0))
    raise ValueError(f"optimizer={name!r}")


def device_tag(device) -> str:
    """기기 구분 태그. Public 저장소에 컴퓨터 이름(실명일 수 있음)을 남기지 않으려고 hostname 대신 씁니다."""
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    return "desktop" if "4070" in name else ("laptop" if "5060" in name else "other")


def env_info(device, cfg, params) -> dict:
    return {
        "device": device_tag(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "seed": cfg["seed"],
        "params": params,
    }


def plot_curves(hist: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], marker="o", label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], marker="o", label="val")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(hist["epoch"], hist["train_acc"], marker="o", label="train acc")
    ax[1].plot(hist["epoch"], hist["val_acc"], marker="o", label="val acc")
    ax[1].plot(hist["epoch"], hist["val_macro_f1"], marker="o", label="val macro F1")
    ax[1].set(title="Accuracy / Macro F1", xlabel="epoch", ylim=(0, 1))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cm(cm, path: Path, title: str):
    cm = np.array(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, help="config의 epochs 덮어쓰기 (시간 측정용)")
    ap.add_argument("--max-batches", type=int, help="epoch당 배치 수 제한 (코드 점검용)")
    ap.add_argument("--out-root", default=str(ROOT / "outputs" / "runs"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.epochs:
        cfg["epochs"] = args.epochs
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpu_tag = device_tag(device)
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{cfg['name']}_{gpu_tag}"
    if args.max_batches:
        run_id += f"_smoke{args.max_batches}"
    out = Path(args.out_root) / run_id
    out.mkdir(parents=True, exist_ok=False)

    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(out / "train.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))

    train_loader, val_loader, val_ds = make_loaders(cfg)
    model = build_model(cfg["mode"], train_scope=cfg.get("train_scope")).to(device)
    bn_before = {k: model.get_submodule(k).running_mean.clone() for k in BN_CHECK}
    params = count_params(model)
    optimizer = make_optimizer(cfg, model)
    # STEP 8 추가: label_smoothing은 Train 손실에만 넣고, Val loss는 항상 일반 CE로 잽니다(기존 run과 비교 가능하게).
    # 키가 없으면 0.0이라 기존 config와 결과가 같습니다.
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    val_criterion = nn.CrossEntropyLoss()

    env = env_info(device, cfg, params)
    cfg_saved = {**cfg, "max_batches": args.max_batches,
                 "n_train": len(train_loader.dataset), "n_val": len(val_ds)}
    (out / "config.json").write_text(json.dumps(cfg_saved, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"run={run_id} gpu={env['gpu']} trainable={params['trainable']:,} "
             f"train={cfg_saved['n_train']} val={cfg_saved['n_val']}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows, best = [], {"macro_f1": -1.0}
    t_start = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, args.max_batches)
        va = evaluate(model, val_loader, val_criterion, device, args.max_batches)
        rows.append({"epoch": ep, "train_loss": tr["loss"], "train_acc": tr["acc"],
                     "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"],
                     "train_sec": tr["sec"], "val_sec": va["sec"]})
        flag = ""
        if va["macro_f1"] > best["macro_f1"]:
            best = {"epoch": ep, "macro_f1": va["macro_f1"], "labels": va["labels"], "preds": va["preds"],
                    "probs": va["probs"]}
            torch.save({"model": model.state_dict(), "epoch": ep, "config": cfg}, out / "best.pt")
            flag = " *best"
        log.info(f"ep {ep:3d} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
                 f"val loss {va['loss']:.4f} acc {va['acc']:.4f} F1 {va['macro_f1']:.4f} | "
                 f"{tr['sec']:.1f}s+{va['sec']:.1f}s{flag}")
        pd.DataFrame(rows).to_csv(out / "history.csv", index=False)
    total_sec = time.perf_counter() - t_start
    bn_unchanged = {k: bool(torch.equal(bn_before[k], model.get_submodule(k).running_mean)) for k in BN_CHECK}
    log.info(f"BN running_mean unchanged after training: {bn_unchanged}")

    hist = pd.DataFrame(rows)
    m = detailed_metrics(best["labels"], best["preds"], CLASS_NAMES)
    metrics = {
        "best_epoch": best["epoch"],
        "val": m,
        "last_epoch_val_macro_f1": float(hist["val_macro_f1"].iloc[-1]),
        "time": {
            "gpu": env["gpu"],
            "total_sec": total_sec,
            "train_sec_per_epoch_mean": float(hist["train_sec"].mean()),
            "train_sec_per_epoch_mean_excl_first": float(hist["train_sec"].iloc[1:].mean()) if len(hist) > 1 else None,
            "val_sec_per_epoch_mean": float(hist["val_sec"].mean()),
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        },
        "trainable_params": params["trainable"],
        "bn_running_mean_unchanged": bn_unchanged,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    n = len(best["preds"])
    pred_df = pd.DataFrame({"image_id": val_ds.image_ids[:n], "label": best["labels"], "pred": best["preds"]})
    probs = best["probs"]
    for i in range(probs.shape[1]):
        pred_df[f"p_{i}"] = probs[:, i]
    srt = np.sort(probs, 1)
    pred_df["top1_prob"] = srt[:, -1]
    pred_df["top2_class"] = np.argsort(probs, 1)[:, -2]
    pred_df["margin"] = srt[:, -1] - srt[:, -2]  # STEP 6~7 사례 선정용 (2장 2강 2-3)
    pred_df.to_csv(out / "val_predictions.csv", index=False)
    plot_curves(hist, out / "curves.png", f"{cfg['name']} ({env['gpu']})")
    plot_cm(m["confusion_matrix"], out / "confusion_matrix.png",
            f"{cfg['name']} val, best ep {best['epoch']} (F1 {m['macro_f1']:.3f})")
    log.info(f"done: best ep {best['epoch']} val macroF1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f} | "
             f"total {total_sec / 60:.1f} min | out={out}")


if __name__ == "__main__":
    main()
