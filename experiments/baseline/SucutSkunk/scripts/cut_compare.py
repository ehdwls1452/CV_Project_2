"""STEP 8 실험 2: 잘림(cut) 태그 기준 run 비교 (Val만, test는 읽지 않음).

실행: python -m scripts.cut_compare --runs <run_dir> [<run_dir> ...] --tag step8_crop

STEP 6 태그 표본(outputs/analysis/step6/condition_tags.csv, 385장)은 이전 두 run(데스크탑 Full, 노트북 Scratch)의
오답 전부(w_sample=1)와 두 run이 모두 맞힌 사진 중 클래스별 표본(w_sample>1)으로 뽑았습니다.
뽑는 기준이 여기서 비교하는 run들과 무관하므로 두 가지를 계산합니다.
1. 고정 집합 비교 (주): 태그 표본 안 cut=1 / cut=0 사진에서 run별 오답 수 (전체, 클래스별)
2. 가중 추정 (보조): 오류율(cut) = Σ w·오답 / Σ w. 이전 두 run이 모두 맞힌 사진의 새 오답은 약 1/w만
   표본에 들어 있어 불확실성이 큽니다.
태그는 분석에만 쓰고 모델 입력이나 라벨로 쓰지 않습니다.

산출물: outputs/analysis/<tag>/cut_fixed_set.csv, cut_fixed_set_by_class.csv, cut_weighted.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
TAGS = ROOT / "outputs" / "analysis" / "step6" / "condition_tags.csv"


def run_label(run_dir: Path) -> str:
    # 20261204-141933_transfer_full_laptop → transfer_full_laptop
    return run_dir.name.split("_", 1)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = ROOT / "outputs" / "analysis" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    tags = pd.read_csv(TAGS, encoding="utf-8-sig")[["image_id", "cut", "w_sample", "label"]]
    labels = []
    for r in args.runs:
        rd = Path(r)
        lab = run_label(rd)
        p = pd.read_csv(rd / "val_predictions.csv")[["image_id", "label", "pred"]]
        m = tags.merge(p, on="image_id", suffixes=("", "_p"), how="left")
        assert m["pred"].notna().all(), f"{lab}: 태그 표본 이미지가 예측에 없음"
        assert (m["label"] == m["label_p"]).all()
        tags[f"wrong_{lab}"] = (m["pred"] != m["label"]).astype(int).to_numpy()
        labels.append(lab)

    rows = []
    for cut in [1, 0]:
        g = tags[tags["cut"] == cut]
        row = {"cut": cut, "n_tagged": len(g)}
        for lab in labels:
            row[f"wrong_{lab}"] = int(g[f"wrong_{lab}"].sum())
        rows.append(row)
    fixed = pd.DataFrame(rows)
    fixed.to_csv(out / "cut_fixed_set.csv", index=False)
    print("[1] 고정 집합(태그 표본) 오답 수\n", fixed.to_string(index=False))

    rows = []
    for (c, cut), g in tags.groupby(["label", "cut"]):
        row = {"class": CLASS_NAMES[c], "cut": cut, "n_tagged": len(g)}
        for lab in labels:
            row[f"wrong_{lab}"] = int(g[f"wrong_{lab}"].sum())
        rows.append(row)
    bycls = pd.DataFrame(rows)
    bycls.to_csv(out / "cut_fixed_set_by_class.csv", index=False)
    print("\n[1] 클래스별\n", bycls.to_string(index=False))

    rows = []
    for cut in [1, 0]:
        g = tags[tags["cut"] == cut]
        w = g["w_sample"].to_numpy()
        row = {"cut": cut, "est_images": round(w.sum())}
        for lab in labels:
            e = g[f"wrong_{lab}"].to_numpy()
            row[f"err_{lab}"] = round(float(np.sum(w * e) / w.sum()), 3)
            row[f"wrong_in_resampled_{lab}"] = int(e[w > 1].sum())  # 가중치 큰 행의 오답 수 (불확실성 표시)
        rows.append(row)
    wt = pd.DataFrame(rows)
    wt.to_csv(out / "cut_weighted.csv", index=False)
    print("\n[2] 가중 추정 오류율 (wrong_in_resampled = 가중치 >1 행에서 나온 오답 수)\n", wt.to_string(index=False))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
