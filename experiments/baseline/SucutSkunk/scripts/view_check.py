"""STEP 8 추가 실험 (1): Val jacket·top 앞/뒷모습(시점) 블라인드 태깅과 시점별 오류율 (Val만, GPU 사용 없음).

실행:
  python -m scripts.view_check sheets     # 태깅 시트·템플릿 만들기 (정답·예측 없이 번호만)
  python -m scripts.view_check analyze    # tags_part_{A,B,C}.csv를 합쳐 시점별 오류율 계산

구성 (seed 20261204로 674장을 섞음):
  no 0~19   공통(common): 태깅 담당 A/B/C 3명이 모두 태깅 → 일치율, 최종 태그는 다수결
  no 20~673 A/B/C가 순서대로 3등분 (218장씩)
산출물 (outputs/analysis/step8_view/):
  view_template.csv   no, part (라벨·image_id 없음, 태깅 담당에게 주는 양식)
  view_key.csv        no → image_id (분석용, 태깅 담당에게 주지 않음)
  view_tags.csv       병합된 최종 태그 (no, image_id, view, unsure, note, 공통은 3명 태그)
  agreement.txt       공통 20장 3명 일치율
  view_rates.csv      클래스 × 시점별 장수, 6 run 평균 오류율, 6 run 모두 틀린 비율, jacket→top·top→jacket 비율
  summary.txt         화면 출력
  시트(사진 포함, Git 제외): outputs/samples/tagging/step8_view/{common,A,B,C}_XX.jpg
- 태그는 분석에만 씁니다. 모델 입력이나 라벨로 쓰지 않습니다.
"""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.always_wrong import RUNS
from scripts.analyze_val import load_run, md_table, save_sheet, val_meta
from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "analysis" / "step8_view"
SHEETS = ROOT / "outputs" / "samples" / "tagging" / "step8_view"
SEED = 20261204
N_COMMON = 20
PARTS = ["A", "B", "C"]
VIEWS = ["front", "back", "side", "detail"]
JACKET, TOP = CLASS_NAMES.index("jacket"), CLASS_NAMES.index("top")


def build_key() -> pd.DataFrame:
    meta = val_meta()
    sel = meta[meta["target_id"].isin([JACKET, TOP])]
    ids = sel.index.to_numpy().copy()  # index 배열은 읽기 전용이라 복사 후 섞음
    np.random.default_rng(SEED).shuffle(ids)
    key = pd.DataFrame({"no": np.arange(len(ids)), "image_id": ids})
    rest = len(ids) - N_COMMON
    bounds = [N_COMMON + rest * i // 3 for i in range(4)]
    key["part"] = "common"
    for p, lo, hi in zip(PARTS, bounds[:-1], bounds[1:]):
        key.loc[(key["no"] >= lo) & (key["no"] < hi), "part"] = p
    return key


def cmd_sheets(args):
    OUT.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    key = build_key()
    key[["no", "image_id"]].to_csv(OUT / "view_key.csv", index=False, encoding="utf-8-sig")
    tpl = key[["no", "part"]].assign(view="", unsure="", note="")
    tpl.to_csv(OUT / "view_template.csv", index=False, encoding="utf-8-sig")
    paths = val_meta()["image_path"]
    n = 0
    for part in ["common"] + PARTS:
        sub = key[key["part"] == part]
        for k in range(0, len(sub), 20):
            save_sheet(sub.iloc[k:k + 20], paths, SHEETS / f"{part}_{k // 20 + 1:02d}.jpg")
            n += 1
    print(key["part"].value_counts().reindex(["common"] + PARTS).to_dict(), f"시트 {n}장 → {SHEETS}")


def load_parts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """각 담당의 태그를 읽어 (최종 태그, 공통 20장 3명 태그)를 반환."""
    key = build_key().set_index("no")
    frames = {}
    for p in PARTS:
        t = pd.read_csv(OUT / f"tags_part_{p}.csv", encoding="utf-8-sig").fillna({"unsure": 0, "note": ""})
        t["view"] = t["view"].str.strip().str.lower()
        bad = t.loc[~t["view"].isin(VIEWS), "no"].tolist()
        assert not bad, f"{p}: 허용되지 않은 view 값 no={bad}"
        want = set(key.index[key["part"].isin(["common", p])])
        assert set(t["no"]) == want, f"{p}: 담당 번호 불일치 (빠짐 {sorted(want - set(t['no']))[:10]}, 추가 {sorted(set(t['no']) - want)[:10]})"
        frames[p] = t.set_index("no")
    common = pd.DataFrame({p: frames[p].loc[key.index[key["part"] == "common"], "view"] for p in PARTS})
    def vote(r):
        vc = r.value_counts()
        return vc.index[0] if vc.iloc[0] >= 2 else "split"
    common["majority"] = common.apply(vote, axis=1)
    rows = []
    for no, r in key.iterrows():
        if r["part"] == "common":
            v = common.loc[no, "majority"]
            uns = int(v == "split" or any(frames[p].loc[no, "unsure"] for p in PARTS))
            note = " / ".join(f"{p}:{frames[p].loc[no, 'note']}" for p in PARTS if frames[p].loc[no, "note"])
            if v == "split":  # 3명 모두 다름 → A의 태그를 쓰고 unsure 표시
                v = common.loc[no, "A"]
        else:
            f = frames[r["part"]].loc[no]
            v, uns, note = f["view"], int(bool(f["unsure"])), f["note"]
        rows.append({"no": no, "image_id": r["image_id"], "part": r["part"], "view": v, "unsure": uns, "note": note})
    return pd.DataFrame(rows), common


def cmd_analyze(args):
    tags, common = load_parts()
    buf = io.StringIO()
    with redirect_stdout(buf):
        # 공통 20장 일치율
        all3 = (common[PARTS].nunique(axis=1) == 1).mean()
        pair = {f"{a}-{b}": (common[a] == common[b]).mean() for i, a in enumerate(PARTS) for b in PARTS[i + 1:]}
        print(f"## 공통 {len(common)}장 일치율\n3명 모두 일치 {all3:.2f} ({int(all3 * len(common))}/{len(common)}), "
              + ", ".join(f"{k} {v:.2f}" for k, v in pair.items())
              + f", 3명 모두 다름 {int((common['majority'] == 'split').sum())}장")
        print(md_table(common.reset_index()))

        # 6 run 예측 결합
        preds = {k: load_run(ROOT / "outputs" / "runs" / r)["pred"] for k, r in RUNS.items()}
        lab = preds["laptop_s42"]["label"]
        P = pd.DataFrame({k: p["pred"] for k, p in preds.items()})
        df = tags.set_index("image_id")
        df["label"] = lab.reindex(df.index)
        assert df["label"].notna().all() and df["label"].isin([JACKET, TOP]).all()
        Pd = P.reindex(df.index)
        wrong = Pd.ne(df["label"], axis=0)
        df["err_rate"] = wrong.mean(axis=1)
        df["all6"] = wrong.all(axis=1)
        df["to_other"] = Pd.eq(np.where(df["label"] == JACKET, TOP, JACKET), axis=0).mean(axis=1)  # jacket→top 또는 top→jacket
        df["cls"] = df["label"].map(dict(enumerate(CLASS_NAMES)))

        def summarize(d):
            g = d.groupby(["cls", "view"])
            r = pd.DataFrame({"n": g.size(), "n_unsure": g["unsure"].sum(), "mean_err_6run": g["err_rate"].mean(),
                              "all6_wrong_rate": g["all6"].mean(), "n_all6_wrong": g["all6"].sum(),
                              "to_other_rate": g["to_other"].mean()})
            return r.reindex(pd.MultiIndex.from_product([["jacket", "top"], VIEWS], names=["cls", "view"])).dropna(subset=["n"])
        rates = summarize(df).round(4)
        rates.to_csv(OUT / "view_rates.csv", encoding="utf-8-sig")
        print("\n## 클래스 × 시점 (전체 태그)\nto_other_rate: jacket 행은 jacket→top, top 행은 top→jacket 예측 비율(6 run 평균)")
        print(md_table(rates.reset_index()))
        sure = summarize(df[df["unsure"] == 0]).round(4)
        sure.to_csv(OUT / "view_rates_sure.csv", encoding="utf-8-sig")
        print("\n## 클래스 × 시점 (unsure 제외)")
        print(md_table(sure.reset_index()))
        # 클래스별 전체(시점 무관) 기준
        base = df.groupby("cls").agg(n=("view", "size"), mean_err_6run=("err_rate", "mean"),
                                     all6_wrong_rate=("all6", "mean"), to_other_rate=("to_other", "mean")).round(4)
        print("\n## 클래스 전체")
        print(md_table(base.reset_index()))
        # 6 run 모두 틀린 사진의 시점 구성
        aw = df[df["all6"]].groupby(["cls", "view"]).size().rename("n_all6").reset_index()
        print("\n## 6 run 모두 틀린 사진의 시점 구성")
        print(md_table(aw))
        tags.to_csv(OUT / "view_tags.csv", index=False, encoding="utf-8-sig")
        # 사람 검토용 시트: jacket·top의 back/side 태그 사진 (사진 아래 태그·오류 run 수, Git 제외 경로)
        paths = val_meta()["image_path"]
        for cls in ["jacket", "top"]:
            sub = df[(df["cls"] == cls) & df["view"].isin(["back", "side"])].reset_index()
            lab = {r["no"]: (f"#{r['no']} {r['view']}{' ?' if r['unsure'] else ''} err{int(round(r['err_rate'] * 6))}/6",
                             bool(r["unsure"])) for _, r in sub.iterrows()}
            for k in range(0, len(sub), 20):
                save_sheet(sub.iloc[k:k + 20], paths, SHEETS / f"review_{cls}_backside_{k // 20 + 1:02d}.jpg", lab)
    text = buf.getvalue()
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    (OUT / "agreement.txt").write_text(text.split("\n## 클래스")[0], encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sheets").set_defaults(func=cmd_sheets)
    sp.add_parser("analyze").set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
