"""STEP 8 추가 실험 (3): 변형 검사 결과(robustness_check)를 seed 쌍으로 비교 (GPU 사용 없음).

실행: python -m scripts.robust_compare --base outputs/analysis/step8_robust_laptop --new outputs/analysis/step8_robust_rotgray \
        --out outputs/analysis/step8_rotgray
  base/new의 summary.csv·pairs.csv에서 run 순서대로(seed 42·43·44) 짝을 짓습니다.
산출물 (--out):
  robust_pairs.csv     변형 × seed: 기준 Δ, 새 run Δ, 하락이 줄었는지
  robust_summary.csv   변형별 3 seed 평균 Δ와 "3 seed 모두 하락이 줄었는지"
  jt_pairs.csv         변형별 jacket→top·top→jacket 오답 수 (3 seed 평균)
"""
import argparse
from pathlib import Path

import pandas as pd

from scripts.analyze_val import md_table

NOT_TRAINED = ["slic_fine", "slic_coarse", "crop_0.85", "bright_+0.4"]  # 학습 증강에 넣지 않은 변형
TRAINED = ["rot_-10", "rot_+10", "rot_-5", "rot_+5", "gray"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = {k: pd.read_csv(Path(p) / "summary.csv") for k, p in [("base", a.base), ("new", a.new)]}
    runs = {k: list(dict.fromkeys(s["run"])) for k, s in S.items()}
    assert len(runs["base"]) == len(runs["new"]) == 3
    rows = []
    for i, seed in enumerate([42, 43, 44]):
        b = S["base"][S["base"]["run"] == runs["base"][i]].set_index("variant")
        n = S["new"][S["new"]["run"] == runs["new"][i]].set_index("variant")
        for v in b.index:
            rows.append({"variant": v, "seed": seed, "base_f1": b.loc[v, "macro_f1"], "new_f1": n.loc[v, "macro_f1"],
                         "base_d": b.loc[v, "d_macro_f1"], "new_d": n.loc[v, "d_macro_f1"],
                         "base_changed": b.loc[v, "changed_rate"], "new_changed": n.loc[v, "changed_rate"]})
    d = pd.DataFrame(rows)
    d["drop_smaller"] = d["new_d"] > d["base_d"]
    d.round(4).to_csv(out / "robust_pairs.csv", index=False)
    g = d.groupby("variant", sort=False).agg(base_f1=("base_f1", "mean"), new_f1=("new_f1", "mean"),
                                             base_d=("base_d", "mean"), new_d=("new_d", "mean"),
                                             n_seed_smaller=("drop_smaller", "sum"))
    g["all3_smaller"] = g["n_seed_smaller"] == 3
    g["group"] = ["not_trained" if v in NOT_TRAINED else "trained" if v in TRAINED else "-" for v in g.index]
    g = g.round(4)
    g.to_csv(out / "robust_summary.csv")
    # jacket↔top 혼동 수
    P = {k: pd.read_csv(Path(p) / "pairs.csv") for k, p in [("base", a.base), ("new", a.new)]}
    jt = []
    for k, p in P.items():
        for (t, pr), name in [(("jacket", "top"), "j2t"), (("top", "jacket"), "t2j")]:
            q = p[(p["true"] == t) & (p["pred"] == pr)]
            m = q.groupby("variant")["n"].sum() / 3
            jt.append(m.rename(f"{k}_{name}"))
    jt = pd.concat(jt, axis=1).fillna(0).round(1)
    jt.to_csv(out / "jt_pairs.csv")
    print(md_table(g.reset_index()))
    print()
    print(md_table(jt.reset_index(), fmt=".1f"))
    nt = g.loc[g["group"] == "not_trained"]
    print(f"\n학습에 넣지 않은 변형 중 3 seed 모두 하락이 줄어든 것: {int(nt['all3_smaller'].sum())}/{len(nt)} "
          f"({', '.join(nt.index[nt['all3_smaller']]) or '없음'})")


if __name__ == "__main__":
    main()
