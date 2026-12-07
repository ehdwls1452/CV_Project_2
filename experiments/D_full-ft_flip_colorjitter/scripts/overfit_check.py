"""STEP 8 추가 분석 (2)(4): 과적합·과신 지표 (Val만, GPU 사용 없음).

run마다 history.csv(곡선)와 val_predictions.csv(best 체크포인트 예측)로 계산합니다.
- Val loss: best epoch / 최저(epoch) / 마지막 / 16~30 epoch 평균
- Train−Val: Accuracy 차이(best / 마지막), Val−Train loss 차이(best / 마지막), 마지막 Train loss
- ECE: 15구간(top1 확률 기준, 같은 폭), Σ (n_b / N) |acc_b − conf_b|
- 확신도 높은 오답: top1 확률 ≥ 0.95인 오답 수
- Macro F1 (보조)

실행: python -m scripts.overfit_check --runs <label>=<run_dir> ... --out outputs/analysis/<name> [--diagram a,b]
  --diagram: reliability diagram에 함께 그릴 label 목록(쉼표). 사진이 없는 그림이라 outputs/figures/에도 복사합니다.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
N_BINS = 15
HIGH_CONF = 0.95


def ece_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> tuple[float, pd.DataFrame]:
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)  # (lo, hi] 구간, 첫 구간은 0 포함
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        acc = float(correct[m].mean()) if n else np.nan
        cf = float(conf[m].mean()) if n else np.nan
        if n:
            ece += n / len(conf) * abs(acc - cf)
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": n, "acc": acc, "conf": cf})
    return ece, pd.DataFrame(rows)


def run_metrics(label: str, run_dir: Path) -> tuple[dict, pd.DataFrame]:
    h = pd.read_csv(run_dir / "history.csv")
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    p = pd.read_csv(run_dir / "val_predictions.csv")
    b = met["best_epoch"]
    hb, hl = h.iloc[b - 1], h.iloc[-1]
    late = h[(h.epoch >= 16) & (h.epoch <= 30)]
    correct = (p.label == p.pred).values
    ece, bins = ece_bins(p.top1_prob.values, correct)
    probs = p[[f"p_{i}" for i in range(5)]].values
    nll = float(-np.log(np.clip(probs[np.arange(len(p)), p.label.values], 1e-12, 1)).mean())
    row = {
        "label": label, "run": run_dir.name, "device": env.get("device"), "seed": env.get("seed"),
        "best_epoch": b, "macro_f1": f1_score(p.label, p.pred, average="macro"),
        "val_loss_best": hb.val_loss, "val_nll_from_preds": nll,
        "val_loss_min": h.val_loss.min(), "val_loss_min_epoch": int(h.val_loss.idxmin() + 1),
        "val_loss_last": hl.val_loss, "val_loss_16_30_mean": late.val_loss.mean(),
        "train_loss_last": hl.train_loss,
        "gap_acc_best": hb.train_acc - hb.val_acc, "gap_acc_last": hl.train_acc - hl.val_acc,
        "gap_loss_best": hb.val_loss - hb.train_loss, "gap_loss_last": hl.val_loss - hl.train_loss,
        "ece15": ece, "n_wrong": int((~correct).sum()),
        "n_wrong_conf95": int(((~correct) & (p.top1_prob.values >= HIGH_CONF)).sum()),
        "mean_conf_wrong": float(p.top1_prob.values[~correct].mean()),
        "mean_conf_right": float(p.top1_prob.values[correct].mean()),
    }
    bins.insert(0, "label", label)
    return row, bins


def plot_diagram(bins: pd.DataFrame, labels: list[str], path: Path, title: str):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    for lab in labels:
        b = bins[(bins.label == lab) & (bins.n > 0)]
        ax[0].plot(b.conf, b.acc, marker="o", ms=3, label=lab)
        ax[1].bar(b.bin_lo + (labels.index(lab) + 0.5) / (len(labels) + 1) / N_BINS, b.n,
                  width=1 / N_BINS / (len(labels) + 1), label=lab)
    ax[0].set(xlabel="confidence (top1 prob, bin mean)", ylabel="accuracy", title="Reliability (15 bins)",
              xlim=(0, 1), ylim=(0, 1))
    ax[1].set(xlabel="confidence bin", ylabel="images", yscale="log", title="Images per bin (log)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--diagram", action="append", default=[], help="쉼표로 나눈 label 목록 (여러 번 가능)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, bins = [], []
    for s in args.runs:
        lab, d = s.split("=", 1)
        r, b = run_metrics(lab, Path(d))
        rows.append(r)
        bins.append(b)
    df, bins = pd.DataFrame(rows), pd.concat(bins, ignore_index=True)
    df.to_csv(out / "overfit_metrics.csv", index=False, float_format="%.4f")
    bins.to_csv(out / "calibration_bins.csv", index=False, float_format="%.4f")
    for k, spec in enumerate(args.diagram):
        labs = spec.split(",")
        p = out / f"reliability_{k}.png"
        plot_diagram(bins, labs, p, f"{out.name}: " + " vs ".join(labs))
        shutil.copy(p, ROOT / "outputs" / "figures" / f"{out.name}_reliability_{k}.png")
    cols = ["label", "best_epoch", "macro_f1", "val_loss_best", "val_loss_min", "val_loss_last", "val_loss_16_30_mean",
            "train_loss_last", "gap_acc_best", "gap_acc_last", "gap_loss_last", "ece15", "n_wrong", "n_wrong_conf95"]
    print(df[cols].round(4).to_string(index=False))
    print("check: |val_loss_best − NLL from preds| max =",
          round(float((df.val_loss_best - df.val_nll_from_preds).abs().max()), 5))


if __name__ == "__main__":
    main()
