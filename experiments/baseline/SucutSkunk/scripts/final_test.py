"""STEP 9: 최종 Test 평가. test를 읽는 유일한 스크립트입니다.

사용자가 "최종 모델 확정, test 평가 진행"이라고 명시한 뒤에만 1회 실행합니다.
실행 전에 체크포인트 경로와 설정을 decisions.md에 기록하고, 실행 후 재튜닝하지 않습니다.

실행:
  # 점검 (Val로 같은 경로를 돌려 run의 metrics.json과 일치하는지 확인. test는 읽지 않음)
  python -m scripts.final_test --split val
  # 최종 평가 (1회. 결과 폴더가 이미 있으면 거부)
  python -m scripts.final_test --split test --confirm "최종 모델 확정, test 평가 진행"

- 체크포인트는 아래 FINAL_RUN으로 고정하고, 실행 전에 SHA256이 FINAL_SHA256과 같은지 확인합니다.
- 전처리는 학습 때 Val과 같은 고정 전처리(비율 유지 Resize + Padding, 증강 없음)입니다.
- 산출물(test): outputs/final_test/ — metrics.json, env.json, test_predictions.csv(image_id·정답·예측·확률, 사진 없음),
  confusion_matrix.png, eval.log
- 산출물(val 점검): outputs/final_test_valcheck/ (같은 파일, 다시 실행하면 덮어씀)
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.train import device_tag, env_info, plot_cm, set_seed
from src.data import CLASS_NAMES, load_metadata
from src.dataset import FashionDataset
from src.engine import detailed_metrics, evaluate
from src.model import build_model, count_params
from src.transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
FINAL_RUN = ROOT / "outputs" / "runs" / "20261204-112616_transfer_full_desktop"
FINAL_SHA256 = "954ccb1f8cded6d9b97fe27e5bd187baaaff1330b8dd36e7efd6717a12c1f910"
CONFIRM_TEXT = "최종 모델 확정, test 평가 진행"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--confirm", default="", help=f'test일 때 필수: "{CONFIRM_TEXT}"')
    args = ap.parse_args()

    if args.split == "test":
        if args.confirm != CONFIRM_TEXT:
            sys.exit(f'test 평가는 --confirm "{CONFIRM_TEXT}"가 있어야 실행합니다.')
        out = ROOT / "outputs" / "final_test"
        if out.exists():
            sys.exit(f"{out}가 이미 있습니다. Test 평가는 1회만 합니다.")
    else:
        out = ROOT / "outputs" / "final_test_valcheck"

    ck_path = FINAL_RUN / "best.pt"
    digest = sha256(ck_path)
    if digest != FINAL_SHA256:
        sys.exit(f"체크포인트 SHA256 불일치: {digest} (기록 {FINAL_SHA256})")

    out.mkdir(parents=True, exist_ok=args.split == "val")
    log = logging.getLogger("final_test")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(out / "eval.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    log.addHandler(logging.StreamHandler(sys.stdout))

    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["mode"], train_scope=cfg.get("train_scope"))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    params = count_params(model)

    df = load_metadata(include_test=args.split == "test")
    df = df[df["split"] == args.split]
    ds = FashionDataset(df, build_transform(False, resize=cfg.get("resize", "pad")), allow_test=args.split == "test")
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"],
                        pin_memory=True)
    log.info(f"split={args.split} n={len(ds)} | run={FINAL_RUN.name} best_epoch={ck['epoch']} sha256={digest[:12]}…")

    t0 = time.perf_counter()
    with torch.no_grad():
        r = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    m = detailed_metrics(r["labels"], r["preds"], CLASS_NAMES)
    metrics = {
        "split": args.split,
        "n": len(ds),
        "run": FINAL_RUN.name,
        "checkpoint_sha256": digest,
        "best_epoch": ck["epoch"],
        "loss": float(r["loss"]),
        **m,
        "eval_sec": time.perf_counter() - t0,
        "evaluated_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    env = env_info(device, cfg, params)
    (out / "env.json").write_text(json.dumps({**env, "config": cfg}, indent=2, ensure_ascii=False), encoding="utf-8")

    probs = r["probs"]
    pred_df = pd.DataFrame({"image_id": ds.image_ids, "label": r["labels"], "pred": r["preds"]})
    for i in range(probs.shape[1]):
        pred_df[f"p_{i}"] = probs[:, i]
    pred_df["top1_prob"] = np.sort(probs, 1)[:, -1]
    pred_df.to_csv(out / f"{args.split}_predictions.csv", index=False)
    plot_cm(m["confusion_matrix"], out / "confusion_matrix.png",
            f"final ({FINAL_RUN.name.split('_', 1)[1]}) {args.split}, F1 {m['macro_f1']:.3f}")

    log.info(f"{args.split}: macroF1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f} loss {r['loss']:.4f} "
             f"| {env['gpu']} ({device_tag(device)}) | out={out}")
    if args.split == "val":
        ref = json.loads((FINAL_RUN / "metrics.json").read_text(encoding="utf-8"))["val"]
        same = int((pred_df["pred"].to_numpy() == pd.read_csv(FINAL_RUN / "val_predictions.csv")["pred"].to_numpy()).sum())
        log.info(f"점검: run metrics.json macroF1 {ref['macro_f1']:.4f} acc {ref['accuracy']:.4f} | "
                 f"val_predictions.csv와 예측 일치 {same}/{len(pred_df)}")


if __name__ == "__main__":
    main()
