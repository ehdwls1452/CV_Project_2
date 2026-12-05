"""STEP 8 추가 분석 (3): Full 6 run(노트북·데스크탑 × seed 42·43·44)이 모두 틀린 사진 분석 (Val만, GPU 사용 없음).

실행: python -m scripts.always_wrong [--out outputs/analysis/step8_always_wrong]
산출물:
  per_image.csv       오답이 하나라도 있는 사진: 틀린 run 수 k, 다수 예측, 예측 일치도, 평균 top1 확률, 태그, 대조 표시
  group_compare.csv   늘 틀림(k=6) vs 일부만 틀림(k=1~5) 요약
  pairs.csv           집단별 혼동 쌍(정답 → 다수 예측)
  tags_within_d42.csv 데스크탑 seed 42가 틀린 사진 안에서 늘 틀림 vs 나머지의 태그 비율 (두 집단 모두 태그 있음)
  summary.txt         화면 출력
  그리드(사진 포함, Git 제외): outputs/samples/step8_always_wrong/always_wrong_*.jpg
- subcategory·product_id·태그는 분석에만 씁니다.
"""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_val import load_run, md_table, val_meta
from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
RUNS = {
    "laptop_s42": "20261204-141933_transfer_full_laptop",
    "laptop_s43": "20261204-162739_transfer_full_s43_laptop",
    "laptop_s44": "20261204-164320_transfer_full_s44_laptop",
    "desktop_s42": "20261204-112616_transfer_full_desktop",
    "desktop_s43": "20261204-162755_transfer_full_s43_desktop",
    "desktop_s44": "20261204-163312_transfer_full_s44_desktop",
}
HIGH_CONF = 0.95
STEP7_AMBIGUOUS_ROWS = [10, 21, 30, 31]  # vlm_table.csv의 v10, v21, v30, v31 (행 순서 = v번호)


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = val_meta()
    preds, probs = {}, {}
    for k, r in RUNS.items():
        p = load_run(ROOT / "outputs" / "runs" / r)["pred"]
        preds[k], probs[k] = p["pred"], p["top1_prob"]
    P, Q = pd.DataFrame(preds), pd.DataFrame(probs)
    lab = load_run(ROOT / "outputs" / "runs" / RUNS["laptop_s42"])["pred"]["label"]
    df = pd.DataFrame({"label": lab}).join(meta[["subcategory", "product_id", "image_path"]])
    wrong = P.ne(df["label"], axis=0)
    df["k"] = wrong.sum(1)
    # 틀린 run의 예측 중 최빈 클래스, 그 비율
    def maj(row_pred, row_wrong):
        w = row_pred[row_wrong]
        if len(w) == 0:
            return pd.Series({"maj_pred": np.nan, "maj_share": np.nan})
        vc = w.value_counts()
        return pd.Series({"maj_pred": vc.index[0], "maj_share": vc.iloc[0] / len(w)})
    mj = pd.concat([maj(P.loc[i], wrong.loc[i]) for i in df.index], axis=1).T
    mj.index = df.index
    df = df.join(mj)
    df["mean_top1_wrong"] = Q.where(wrong).mean(1)  # 틀린 run에서의 평균 확신도
    df["n_high_conf_wrong"] = (Q.ge(HIGH_CONF) & wrong).sum(1)
    df["d42_wrong"] = wrong["desktop_s42"]
    return df, wrong


def attach_refs(df: pd.DataFrame) -> pd.DataFrame:
    a = ROOT / "outputs" / "analysis"
    tags = pd.read_csv(a / "step6" / "condition_tags.csv", encoding="utf-8-sig").set_index("image_id")
    df = df.join(tags[["cut", "worn", "other_garment", "bg_complex", "unsure"]])
    ec = pd.read_csv(ROOT / "outputs" / "runs" / RUNS["desktop_s42"] / "error_cases.csv")
    df["step6_label_cand"] = df.index.isin(ec.loc[ec.reason == "high_conf_wrong", "image_id"])
    vt = pd.read_csv(a / "step7" / "vlm_table.csv", encoding="utf-8-sig")
    vt["vid"] = [f"v{i:02d}" for i in range(len(vt))]
    df["step7_vid"] = df.index.map(vt.drop_duplicates("이미지 ID").set_index("이미지 ID")["vid"])
    df["step7_ambiguous"] = df.index.isin(vt.loc[STEP7_AMBIGUOUS_ROWS, "이미지 ID"])
    vr = pd.read_csv(a / "step7" / "vlm_results.csv").query("call == 1").drop_duplicates("image_id").set_index("image_id")
    df["step7_hem"] = df.index.map(vr["hem_position"])
    return df


def product_other(df: pd.DataFrame) -> pd.Series:
    """같은 상품 다른 사진들의 평균 틀린 run 수 (다른 사진이 없으면 NaN)."""
    out = {}
    for pid, g in df.groupby("product_id"):
        for i in g.index:
            o = g.drop(i)
            out[i] = o["k"].mean() if len(o) else np.nan
    return pd.Series(out)


def grid(sub: pd.DataFrame, out_dir: Path):
    from PIL import Image, ImageDraw

    from scripts.eda import letterbox
    from src.data import DATA_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = 240, 300
    sub = sub.sort_values(["label", "maj_pred", "mean_top1_wrong"])
    for n0 in range(0, len(sub), 20):
        chunk = sub.iloc[n0:n0 + 20]
        rows = (len(chunk) + 4) // 5
        sheet = Image.new("RGB", (5 * W, rows * (H + 34)), "white")
        d = ImageDraw.Draw(sheet)
        for j, (iid, r) in enumerate(chunk.iterrows()):
            x, y = (j % 5) * W, (j // 5) * (H + 34)
            sheet.paste(letterbox(DATA_ROOT / r["image_path"], (W, H)), (x, y + 34))
            d.text((x + 4, y + 2), f"#{n0 + j} {CLASS_NAMES[r['label']]} -> {CLASS_NAMES[int(r['maj_pred'])]} "
                                   f"({r['maj_share']:.2f})", fill="black")
            d.text((x + 4, y + 17), f"p={r['mean_top1_wrong']:.2f} {r['subcategory'][:22]}", fill="black")
        sheet.save(out_dir / f"always_wrong_{n0 // 20}.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "analysis" / "step8_always_wrong"))
    ap.add_argument("--no-grid", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, wrong = load_all()
    df = attach_refs(df)
    df["product_other_k"] = product_other(df)
    df["group"] = np.where(df.k == 6, "always", np.where(df.k > 0, "some", "never"))
    err = df[df.k > 0].copy()
    err["true"] = err.label.map(dict(enumerate(CLASS_NAMES)))
    err["maj_pred_name"] = err.maj_pred.astype(int).map(dict(enumerate(CLASS_NAMES)))
    err.drop(columns=["image_path"]).to_csv(out / "per_image.csv", float_format="%.4f")

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("틀린 run 수 k 분포 (Val 1,722장):", df.k.value_counts().sort_index().to_dict())
        print("run별 오답 수:", wrong.sum().to_dict())
        rows = []
        for g in ["always", "some"]:
            s = err[err.group == g]
            rows.append({
                "group": g, "n": len(s),
                "maj_share_mean": s.maj_share.mean(),
                "all_same_wrong_class": (s.maj_share == 1).mean(),
                "mean_top1_wrong": s.mean_top1_wrong.mean(),
                "share_conf>=0.95_in_all_wrong_runs": (s.n_high_conf_wrong == s.k).mean(),
                "in_step6_label_cand(44)": int(s.step6_label_cand.sum()),
                "in_step7_vlm(38)": int(s.step7_vid.notna().sum()),
                "in_step7_ambiguous(4)": int(s.step7_ambiguous.sum()),
                "has_other_photo": int(s.product_other_k.notna().sum()),
                "other_photo_mean_k": s.product_other_k.mean(),
                "other_photo_all_right(k=0)": (s.product_other_k == 0).sum(),
            })
        gc = pd.DataFrame(rows)
        gc.to_csv(out / "group_compare.csv", index=False, float_format="%.4f")
        print("\n[늘 틀림 vs 일부만 틀림]\n" + md_table(gc, ".3f"))

        pr = (err.groupby(["group", "true", "maj_pred_name"]).size().rename("n").reset_index()
              .sort_values(["group", "n"], ascending=[True, False]))
        pr["share"] = pr.n / pr.groupby("group").n.transform("sum")
        pr.to_csv(out / "pairs.csv", index=False, float_format="%.4f")
        for g in ["always", "some"]:
            print(f"\n[혼동 쌍 {g}] (정답 → 다수 예측)\n" + md_table(pr[pr.group == g].head(10), ".3f"))

        d = err[err.d42_wrong].copy()
        d["grp"] = np.where(d.group == "always", "always", "d42_wrong_not_always")
        tg = d.groupby("grp")[["cut", "worn", "other_garment", "bg_complex"]].agg(["mean", "count"])
        tg.columns = [f"{a}_{b}" for a, b in tg.columns]
        tg.to_csv(out / "tags_within_d42.csv", float_format="%.4f")
        print("\n[태그: 데스크탑 s42 오답 안에서]\n" + tg.round(3).to_string())
        # 클래스 구성 교란 확인: 클래스별 cut 비율
        cc = d.pivot_table(index="true", columns="grp", values="cut", aggfunc=["mean", "count"])
        print("\n[클래스별 cut 비율 (데스크탑 s42 오답 안)]\n" + cc.round(3).to_string())

        al = err[err.group == "always"]
        print("\n[늘 틀림 subcategory 상위]\n" + al.subcategory.value_counts().head(10).to_string())
        print("\n[늘 틀림 중 STEP 7 VLM 대상과 밑단]\n" + al.loc[al.step7_vid.notna(), ["step7_vid", "true", "maj_pred_name",
                                                                                     "step7_hem", "step7_ambiguous"]].to_string())
        print("\n[STEP 7 모호 4장의 k]\n" + df.loc[df.step7_ambiguous, ["k"]].assign(
            vid=lambda x: x.index.map(err.step7_vid)).to_string())
        lc = df[df.index.isin(err.index[err.step6_label_cand])]
        print("\n[STEP 6 라벨 오류 후보 44장의 k 분포]", lc.k.value_counts().sort_index().to_dict())
    txt = buf.getvalue()
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    if not args.no_grid:
        grid(df[df.group == "always"].assign(maj_pred=lambda x: x.maj_pred.astype(float)),
             ROOT / "outputs" / "samples" / "step8_always_wrong")


if __name__ == "__main__":
    main()
