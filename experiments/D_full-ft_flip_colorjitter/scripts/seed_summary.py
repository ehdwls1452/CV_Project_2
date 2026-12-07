"""seed 반복 run 요약 (Val만, test는 읽지 않음).

실행: python -m scripts.seed_summary --group <이름>=<run_dir>,<run_dir>,... [--group ...] --tag <tag>

- run별: best epoch, Val Macro F1/Acc, 16~30 epoch F1 평균, 수렴 epoch(F1이 best-0.01 안에 처음 든 epoch),
  오답 수, 클래스별 F1, 학습 가능한 파라미터, epoch당 학습 시간(첫 epoch 제외), GPU
- 그룹별: 위 지표의 seed 평균 ± 표준편차(ddof=1), 그리고 "모든 seed에서 틀린 사진 수"
- 그룹 쌍: 평균 차이와, seed별 값의 범위가 겹치는지
시간은 같은 GPU의 그룹끼리만 비교합니다(표에 GPU를 함께 적음).

산출물: outputs/analysis/<tag>/seed_runs.csv, seed_groups.csv, seed_groups.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent


def run_row(rd: Path) -> dict:
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    h = pd.read_csv(rd / "history.csv")
    f1 = h["val_macro_f1"].to_numpy()
    best = f1.max()
    p = pd.read_csv(rd / "val_predictions.csv")
    row = {
        "run": rd.name, "seed": cfg.get("seed"), "gpu": m["time"]["gpu"],
        "best_epoch": m["best_epoch"], "val_macro_f1": m["val"]["macro_f1"], "val_acc": m["val"]["accuracy"],
        "f1_ep16_30_mean": h.loc[h["epoch"] >= 16, "val_macro_f1"].mean(),
        "conv_epoch": int(h["epoch"].to_numpy()[np.argmax(f1 >= best - 0.01)]),
        "wrong": int((p["pred"] != p["label"]).sum()),
        "trainable_params": m["trainable_params"],
        "train_sec_per_epoch_excl_first": m["time"]["train_sec_per_epoch_mean_excl_first"],
    }
    for c in CLASS_NAMES:
        row[f"{c}_f1"] = m["val"]["per_class"][c]["f1"]
    return row, p.set_index("image_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = ROOT / "outputs" / "analysis" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    rows, groups = [], {}
    num_cols = ["best_epoch", "val_macro_f1", "val_acc", "f1_ep16_30_mean", "conv_epoch", "wrong",
                "train_sec_per_epoch_excl_first"] + [f"{c}_f1" for c in CLASS_NAMES]
    gsum = []
    for g in args.group:
        name, runs = g.split("=", 1)
        preds = []
        for r in runs.split(","):
            row, p = run_row(Path(r))
            row["group"] = name
            rows.append(row)
            preds.append(p)
        gdf = pd.DataFrame([x for x in rows if x["group"] == name])
        groups[name] = gdf
        wrong_all = np.logical_and.reduce([(p["pred"] != p["label"]).to_numpy() for p in preds])
        wrong_any = np.logical_or.reduce([(p["pred"] != p["label"]).to_numpy() for p in preds])
        s = {"group": name, "n_seeds": len(gdf), "gpu": ";".join(sorted(gdf["gpu"].unique())),
             "trainable_params": int(gdf["trainable_params"].iloc[0]),
             "wrong_in_all_seeds": int(wrong_all.sum()), "wrong_in_any_seed": int(wrong_any.sum())}
        for c in num_cols:
            s[f"{c}_mean"] = gdf[c].mean()
            s[f"{c}_std"] = gdf[c].std(ddof=1)
        s["val_macro_f1_min"], s["val_macro_f1_max"] = gdf["val_macro_f1"].min(), gdf["val_macro_f1"].max()
        gsum.append(s)

    runs_df = pd.DataFrame(rows)
    runs_df.round(4).to_csv(out / "seed_runs.csv", index=False)
    gs = pd.DataFrame(gsum)
    gs.round(4).to_csv(out / "seed_groups.csv", index=False)

    lines = [f"# seed 반복 요약 ({args.tag})", "", "평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.", "",
             "| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in gsum:
        pm = lambda c, d=4: f"{s[c + '_mean']:.{d}f} ± {s[c + '_std']:.{d}f}"
        lines.append(f"| {s['group']} | {s['gpu']} | {s['n_seeds']} | {pm('val_macro_f1')} | "
                     f"{s['val_macro_f1_min']:.4f}~{s['val_macro_f1_max']:.4f} | {pm('f1_ep16_30_mean')} | "
                     f"{pm('best_epoch', 1)} | {pm('conv_epoch', 1)} | {pm('wrong', 1)} | {s['wrong_in_all_seeds']} | "
                     f"{s['trainable_params']:,} | {pm('train_sec_per_epoch_excl_first', 2)} |")
    lines += ["", "## 클래스별 F1 (seed 평균 ± 표준편차)", "",
              "| group | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---|" * len(CLASS_NAMES)]
    for s in gsum:
        lines.append(f"| {s['group']} | " + " | ".join(
            f"{s[c + '_f1_mean']:.3f} ± {s[c + '_f1_std']:.3f}" for c in CLASS_NAMES) + " |")
    lines += ["", "## run별", "", "| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['run']} | {r['seed']} | {r['gpu']} | {r['best_epoch']} | {r['val_macro_f1']:.4f} | "
                     f"{r['f1_ep16_30_mean']:.4f} | {r['conv_epoch']} | {r['wrong']} |")
    (out / "seed_groups.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
