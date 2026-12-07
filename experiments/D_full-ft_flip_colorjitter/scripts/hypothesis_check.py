"""STEP 6 보완: H1(종횡비)·H4(밝기)·저대비 가설 확인 (train/val만, test는 읽지 않음).

실행 (저장소 루트):
  python -m scripts.hypothesis_check --runs <run_dir> [<run_dir> ...] [--tag step6_hypotheses]

가설 (docs/decisions.md 2026-12-03 STEP 2·3 기록):
- H1: 비율 유지 Padding 때문에 종횡비가 단서가 되어, 종횡비가 자기 클래스의 전형과 다른 이미지에서 오분류가 몰린다.
- H4: 클래스별 밝기 분포가 달라, 밝기가 자기 클래스의 전형과 다른 이미지에서 오분류가 몰린다.
- 저대비(밝기 표준편차 < 15) Val 이미지의 오류율이 높다.

방법 (두 가지를 함께 봅니다):
1) 클래스 안 구간별 오류율: 각 클래스 안에서 속성값을 3구간(Val 클래스 내 1/3 분위)으로 나눠 오류율을 냅니다.
   클래스 구성이 교란 요인이 되지 않게 클래스 안에서만 비교합니다.
2) "예측 클래스 쪽으로 가까운가": 클래스별 대표값은 Train 중앙값으로 정합니다(Val로 정하지 않음).
   - 오답: 속성값이 정답 클래스 중앙값보다 예측 클래스 중앙값에 더 가까운 비율
   - 기준선: 정답 사진에서, 정답 클래스보다 2순위 예측 클래스 중앙값에 더 가까운 비율
   오답 쪽 비율이 기준선보다 뚜렷하게 높으면, 속성이 예측을 끌어당긴다는 가설과 맞는 방향입니다.
- 속성(종횡비·밝기·대비)은 분석에만 쓰고 모델 입력이나 라벨로 쓰지 않습니다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = ROOT / "outputs" / "analysis"
LOW_CONTRAST = 15.0  # quality_check.py와 같은 기준


def pixel_stats(path: Path) -> tuple[float, float]:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("RGB").convert("L"), dtype=np.float32)
    return float(gray.mean()), float(gray.std())


def load_runs(run_dirs: list[str]) -> dict[str, pd.DataFrame]:
    runs = {}
    for d in run_dirs:
        name = Path(d).name.split("_", 1)[1]  # 예: scratch_base_laptop
        p = pd.read_csv(Path(d) / "val_predictions.csv")
        runs[name] = p[["image_id", "label", "pred", "top2_class"]]
    return runs


def within_class_bins(val: pd.DataFrame, col: str, runs: dict) -> pd.DataFrame:
    rows = []
    for c, g in val.groupby("target_id"):
        bins = pd.qcut(g[col], 3, labels=["low", "mid", "high"])
        for b, gb in g.groupby(bins, observed=True):
            row = {"class": CLASS_NAMES[c], "bin": b, "n": len(gb),
                   f"{col}_min": round(gb[col].min(), 3), f"{col}_max": round(gb[col].max(), 3)}
            for r in runs:
                row[f"err_{r}"] = round((~gb[f"ok_{r}"]).mean(), 3)
                row[f"wrong_{r}"] = int((~gb[f"ok_{r}"]).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def pull_toward_pred(val: pd.DataFrame, col: str, med: pd.Series, runs: dict) -> pd.DataFrame:
    rows = []
    x = val[col].to_numpy()
    d_true = np.abs(x - med.loc[val["target_id"]].to_numpy())
    for r in runs:
        ok = val[f"ok_{r}"].to_numpy()
        d_pred = np.abs(x - med.loc[val[f"pred_{r}"]].to_numpy())
        d_top2 = np.abs(x - med.loc[val[f"top2_{r}"]].to_numpy())
        wrong_closer = (d_pred < d_true)[~ok]
        correct_closer = (d_top2 < d_true)[ok]
        rows.append({"attr": col, "run": r,
                     "wrong_n": int((~ok).sum()), "wrong_closer_to_pred": round(wrong_closer.mean(), 3),
                     "correct_n": int(ok.sum()), "correct_closer_to_top2 (baseline)": round(correct_closer.mean(), 3)})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="step6_hypotheses")
    ap.add_argument("--tags", help="STEP 6 조건 태그 csv (cut 교란 확인용), 예: outputs/analysis/step6/condition_tags.csv")
    args = ap.parse_args()
    out = ANALYSIS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)

    df = load_metadata()  # train/val만
    assert (df["split"] != "test").all()
    df["aspect"] = df["width"] / df["height"]
    stats = [pixel_stats(DATA_ROOT / p) for p in df["image_path"]]
    df["brightness"], df["contrast"] = zip(*stats)

    train, val = df[df["split"] == "train"], df[df["split"] == "val"].copy()
    runs = load_runs(args.runs)
    for r, p in runs.items():
        p = p.set_index("image_id").loc[val["image_id"]]
        assert (p["label"].to_numpy() == val["target_id"].to_numpy()).all()
        val[f"pred_{r}"] = p["pred"].to_numpy()
        val[f"top2_{r}"] = p["top2_class"].to_numpy()
        val[f"ok_{r}"] = val[f"pred_{r}"] == val["target_id"]

    med = train.groupby("target_id")[["aspect", "brightness"]].median()
    med.index.name = "class"
    print("Train 클래스별 중앙값\n", med.rename(index=dict(enumerate(CLASS_NAMES))).round(3).to_string())
    med.rename(index=dict(enumerate(CLASS_NAMES))).round(4).to_csv(out / "train_class_medians.csv")

    pulls = []
    for col in ["aspect", "brightness"]:
        bins = within_class_bins(val, col, runs)
        bins.to_csv(out / f"{col}_within_class_bins.csv", index=False)
        print(f"\n[{col}] 클래스 안 3구간 오류율\n", bins.to_string(index=False))
        pulls.append(pull_toward_pred(val, col, med[col], runs))
    pulls = pd.concat(pulls)
    pulls.to_csv(out / "pull_toward_pred.csv", index=False)
    print("\n[예측 클래스 쪽으로 가까운 비율]\n", pulls.to_string(index=False))

    # 잘림(cut)과의 교란 확인: STEP 6 조건 태그(표본 385장)로 cut=0/1을 나눠 같은 비율을 다시 계산합니다.
    # 태그 표본 = 두 run 중 하나라도 틀린 사진 전부(가중치 1) + 둘 다 맞힌 사진 중 클래스별 표본(가중치 w_sample).
    # 오답은 전부 태깅되어 있고, 정답 기준선은 w_sample로 가중 평균합니다.
    if args.tags:
        tags = pd.read_csv(args.tags, encoding="utf-8-sig")[["image_id", "cut", "w_sample"]]
        tv = val.merge(tags, on="image_id")
        rows = []
        for col in ["aspect", "brightness"]:
            x = tv[col].to_numpy()
            d_true = np.abs(x - med[col].loc[tv["target_id"]].to_numpy())
            for r in runs:
                ok = tv[f"ok_{r}"].to_numpy()
                d_pred = np.abs(x - med[col].loc[tv[f"pred_{r}"]].to_numpy())
                d_top2 = np.abs(x - med[col].loc[tv[f"top2_{r}"]].to_numpy())
                for cut in [0, 1]:
                    m = tv["cut"].to_numpy() == cut
                    w = tv["w_sample"].to_numpy()
                    wm, cm = (~ok) & m, ok & m
                    rows.append({"attr": col, "run": r, "cut": cut,
                                 "wrong_n": int(wm.sum()), "wrong_closer_to_pred": round((d_pred < d_true)[wm].mean(), 3),
                                 "correct_tagged_n": int(cm.sum()),
                                 "correct_closer_to_top2 (weighted baseline)":
                                     round(np.average((d_top2 < d_true)[cm], weights=w[cm]), 3)})
        bycut = pd.DataFrame(rows)
        bycut.to_csv(out / "pull_toward_pred_by_cut.csv", index=False)
        print("\n[잘림 태그로 나눈 비율 (태그 표본 385장)]\n", bycut.to_string(index=False))

    low = val[val["contrast"] < LOW_CONTRAST]
    rows = []
    for name, g in [("low_contrast", low), ("all_val", val)]:
        row = {"group": name, "n": len(g)}
        for r in runs:
            row[f"err_{r}"] = round((~g[f"ok_{r}"]).mean(), 3)
            row[f"wrong_{r}"] = int((~g[f"ok_{r}"]).sum())
        rows.append(row)
    lc = pd.DataFrame(rows)
    lc.to_csv(out / "low_contrast.csv", index=False)
    print(f"\n[저대비 < {LOW_CONTRAST}]\n", lc.to_string(index=False))
    detail = low[["image_id", "target_id", "subcategory", "brightness", "contrast"]
                 + [f"pred_{r}" for r in runs]].copy()
    detail["class"] = detail["target_id"].map(dict(enumerate(CLASS_NAMES)))
    detail.round(2).to_csv(out / "low_contrast_images.csv", index=False)
    print(detail.drop(columns="target_id").round(1).to_string(index=False))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
