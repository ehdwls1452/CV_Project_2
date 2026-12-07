"""STEP 6: run 비교와 오류 분석 (Val만, test는 읽지 않음).

실행 (저장소 루트):
  python -m scripts.analyze_val compare  --runs <run_dir> [<run_dir> ...] [--tag step6]
  python -m scripts.analyze_val errors   --run <run_dir> [--n 10]
  python -m scripts.analyze_val tag-template --runs <run_dir> [<run_dir> ...] [--tag step6] [--n-correct 30]
  python -m scripts.analyze_val tag-review   --tags <filled.csv>
  python -m scripts.analyze_val tag-rates    --tags <filled.csv> --run-label <name@device> [--strict]

- compare: 지표·효율 비교 표, 곡선 겹침, 클래스별 F1, 혼동 쌍, subcategory별 오류율, 같은 상품 내 예측 불일치,
  run 간 오답 겹침. 사진이 없는 그림·표만 outputs/analysis/<tag>/ 와 outputs/figures/ 에 저장합니다.
- errors: 오분류 사례 선정(클래스별 확신 높은 오답 + margin 작은 오답)과 그리드. 그리드는 사진이 들어가므로
  outputs/runs/<run>/samples/ 에 .jpg로 저장합니다(Git 제외). 선정 목록 csv는 STEP 7 VLM 대상 후보로 씁니다.
- tag-template: 조건 태그(잘림·배경·착용·다른 의류)를 붙일 표본과 번호 붙은 그리드를 만듭니다.
  표본 = 지정한 run들 중 하나라도 틀린 이미지 전부 + 모든 run이 맞힌 이미지 중 클래스별 무작위 n장.
  정답 표본에는 가중치(그 클래스의 '모두 정답' 수 / 표본 수)를 둡니다. 태그는 이미지 속성이라 run과 무관하게 한 번만 붙입니다.
- tag-review: 태그를 사진 아래 표시한 검토용 시트(애매한 것은 노란 띠)를 만듭니다.
- tag-rates: 태그가 채워진 csv로 조건별 오류율을 계산합니다.
  오류율(조건) = 오답 수 / (오답 수 + 가중 정답 수). 클래스 구성이 교란 요인이 될 수 있어 클래스별로도 냅니다.
- subcategory·product_id·조건 태그는 분석에만 쓰고 모델 입력이나 라벨로 쓰지 않습니다.
- 시간은 같은 기기에서 잰 run끼리만 비교합니다. 표에는 기기·GPU를 함께 적습니다.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.eda import save_grid
from src.data import CLASS_NAMES, load_metadata

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = ROOT / "outputs" / "analysis"
FIG_DIR = ROOT / "outputs" / "figures"
SEED = 42
TAG_COLS = ["cut", "bg_complex", "worn", "other_garment"]
TAG_HELP = {
    "cut": "의류 일부(밑단·소매·목선 등)가 이미지 경계에서 잘림 1/0",
    "bg_complex": "배경이 단색이 아님(실내·실외·무늬) 1/0",
    "worn": "사람이 입은 사진 1 / 상품 단독(마네킹·행거·평면 포함) 0",
    "other_garment": "라벨 상품 외 다른 의류가 눈에 띄게 보임 1/0",
}


# ---------------------------------------------------------------- 로딩
def md_table(df: pd.DataFrame, fmt: str = ".4f") -> str:
    """DataFrame → markdown 표 (tabulate 없이)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else format(v, fmt)
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def val_meta() -> pd.DataFrame:
    df = load_metadata()  # train/val만
    assert (df["split"] != "test").all()
    return df[df["split"] == "val"].set_index("image_id")


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(run_dir / "history.csv")
    pred = pd.read_csv(run_dir / "val_predictions.csv").set_index("image_id")
    label = f"{cfg['name']}@{env.get('device', '?')}"
    return {"dir": run_dir, "cfg": cfg, "env": env, "met": met, "hist": hist, "pred": pred, "label": label}


def with_meta(pred: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    cols = ["subcategory", "product_id", "image_path", "target_id"]
    df = pred.join(meta[cols], how="left")
    assert df["target_id"].notna().all() and (df["target_id"] == df["label"]).all(), "예측 파일과 metadata 라벨 불일치"
    df["correct"] = df["label"] == df["pred"]
    return df


# ---------------------------------------------------------------- compare
def summary_row(r: dict) -> dict:
    h, m, cfg, env = r["hist"], r["met"], r["cfg"], r["env"]
    b = m["best_epoch"]
    hb = h[h["epoch"] == b].iloc[0]
    row = {
        "run": r["label"],
        "mode": cfg["mode"] + (f"/{cfg['train_scope']}" if cfg.get("train_scope") else ""),
        "device": env.get("device"), "gpu": env.get("gpu"), "python": env.get("python"),
        "trainable_params": m["trainable_params"],
        "lr": cfg["lr"], "backbone_lr": cfg.get("backbone_lr"), "weight_decay": cfg.get("weight_decay"),
        "best_epoch": b,
        "val_loss_min_epoch": int(h.loc[h["val_loss"].idxmin(), "epoch"]),
        # 수렴 epoch: Val Macro F1이 처음으로 (최고값 - 0.01) 이상이 된 epoch
        "conv_epoch_f1_within_0.01": int(h.loc[h["val_macro_f1"] >= h["val_macro_f1"].max() - 0.01, "epoch"].min()),
        "val_macro_f1": m["val"]["macro_f1"], "val_acc": m["val"]["accuracy"],
        "last_epoch_val_macro_f1": m["last_epoch_val_macro_f1"],
        "train_acc_at_best": hb["train_acc"], "train_minus_val_acc_at_best": hb["train_acc"] - hb["val_acc"],
        "train_minus_val_acc_last": h["train_acc"].iloc[-1] - h["val_acc"].iloc[-1],
        "total_min": m["time"]["total_sec"] / 60,
        "train_sec_per_epoch_excl_first": m["time"]["train_sec_per_epoch_mean_excl_first"],
        "peak_gpu_mem_mb": m["time"]["peak_gpu_mem_mb"],
    }
    for c in CLASS_NAMES:
        for k in ("precision", "recall", "f1"):
            row[f"{c}_{k[0] if k != 'f1' else 'f1'}"] = m["val"]["per_class"][c][k]
    return row


def confusion_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """정답→예측 쌍별 건수와 정답 클래스 내 비율."""
    n_true = df.groupby("label").size()
    e = df[~df["correct"]].groupby(["label", "pred"]).size().rename("n").reset_index()
    e["rate_in_true_class"] = e["n"] / e["label"].map(n_true)
    e["pair"] = e["label"].map(lambda i: CLASS_NAMES[i]) + "→" + e["pred"].map(lambda i: CLASS_NAMES[i])
    return e.sort_values("n", ascending=False)[["pair", "n", "rate_in_true_class"]]


def subcat_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["label", "subcategory"]).agg(n=("correct", "size"), err=("correct", lambda s: int((~s).sum())))
    g["err_rate"] = g["err"] / g["n"]
    # 오답이 어느 클래스로 갔는지
    top_wrong = (df[~df["correct"]].groupby(["label", "subcategory"])["pred"]
                 .agg(lambda s: CLASS_NAMES[s.value_counts().idxmax()]))
    g["top_wrong_pred"] = top_wrong
    g = g.reset_index()
    g["class"] = g["label"].map(lambda i: CLASS_NAMES[i])
    return g[["class", "subcategory", "n", "err", "err_rate", "top_wrong_pred"]].sort_values(["class", "err_rate"],
                                                                                         ascending=[True, False])


def product_consistency(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    # 상품당 사진은 1~2장이다(data_check.md 3절). 2장인 상품에서 두 사진의 예측 클래스가 다르면 불일치로 센다.
    multi = df.groupby("product_id").filter(lambda g: len(g) == 2)
    assert df.groupby("product_id").size().max() <= 2, "상품당 사진이 3장 이상인 상품이 있음: 불일치 정의를 다시 볼 것"
    g = multi.groupby("product_id").agg(n_img=("pred", "size"), n_pred=("pred", "nunique"),
                                        n_wrong=("correct", lambda s: int((~s).sum())), label=("label", "first"))
    mixed = g[g["n_pred"] > 1]
    summary = {
        "products_with_2_images": len(g),
        "images_in_them": int(g["n_img"].sum()),
        "products_with_mixed_preds": len(mixed),
        "mixed_rate": len(mixed) / max(len(g), 1),
        "all_wrong_products": int((g["n_wrong"] == g["n_img"]).sum()),
    }
    rows = multi[multi["product_id"].isin(mixed.index)].copy()
    rows["class"] = rows["label"].map(lambda i: CLASS_NAMES[i])
    rows["pred_name"] = rows["pred"].map(lambda i: CLASS_NAMES[i])
    return summary, rows.reset_index()[["product_id", "image_id", "class", "pred_name", "correct"]].sort_values(
        ["product_id", "image_id"])


def plot_overlay(runs: list[dict], path: Path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for r in runs:
        h = r["hist"]
        ax[0].plot(h["epoch"], h["val_macro_f1"], label=r["label"])
        ax[1].plot(h["epoch"], h["val_loss"], label=r["label"])
        ax[2].plot(h["epoch"], h["train_acc"] - h["val_acc"], label=r["label"])
    for a, t in zip(ax, ["Val Macro F1", "Val loss", "Train acc - Val acc"]):
        a.set(title=t, xlabel="epoch")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_class_f1(summ: pd.DataFrame, path: Path):
    x = np.arange(len(CLASS_NAMES))
    w = 0.8 / len(summ)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (_, row) in enumerate(summ.iterrows()):
        ax.bar(x + i * w, [row[f"{c}_f1"] for c in CLASS_NAMES], w, label=row["run"])
    ax.set_xticks(x + w * (len(summ) - 1) / 2, CLASS_NAMES)
    ax.set(ylim=(0.5, 1.0), ylabel="Val F1", title="Class F1 by run (best epoch)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cmd_compare(args):
    meta = val_meta()
    runs = [load_run(Path(d)) for d in args.runs]
    out = ANALYSIS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)

    summ = pd.DataFrame([summary_row(r) for r in runs])
    summ.to_csv(out / "compare.csv", index=False)
    show = ["run", "mode", "gpu", "trainable_params", "lr", "backbone_lr", "weight_decay", "best_epoch",
            "val_loss_min_epoch", "conv_epoch_f1_within_0.01", "val_macro_f1", "val_acc",
            "train_minus_val_acc_at_best", "total_min", "train_sec_per_epoch_excl_first"]
    md = [f"# Val 비교 ({args.tag})", "", "시간 열은 같은 GPU끼리만 비교합니다.", "",
          md_table(summ[show], ".4f"), "",
          "## 클래스별 P / R / F1", "",
          md_table(summ[["run"] + [f"{c}_{k}" for c in CLASS_NAMES for k in ("p", "r", "f1")]], ".3f")]

    dfs = {r["label"]: with_meta(r["pred"], meta) for r in runs}
    for lab, df in dfs.items():
        safe = lab.replace("@", "_").replace("/", "_")
        cp = confusion_pairs(df)
        cp.to_csv(out / f"confusion_pairs_{safe}.csv", index=False)
        st = subcat_table(df)
        st.to_csv(out / f"subcategory_{safe}.csv", index=False)
        ps, prow = product_consistency(df)
        prow.to_csv(out / f"product_mixed_{safe}.csv", index=False)
        md += ["", f"## {lab}", "", "### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)", "",
               md_table(cp.head(8), ".3f"), "",
               "### subcategory 오류율 상위 10 (n≥10)", "",
               md_table(st[st["n"] >= 10].sort_values("err_rate", ascending=False).head(10), ".3f"),
               "", "### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)", "", "```", json.dumps(ps, ensure_ascii=False, indent=1), "```"]

    if len(dfs) >= 2:  # run 간 오답 겹침
        labs = list(dfs)
        rows = []
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                wa, wb = ~dfs[a]["correct"], ~dfs[b]["correct"].reindex(dfs[a].index)
                rows.append({"A": a, "B": b, "A_wrong": int(wa.sum()), "B_wrong": int(wb.sum()),
                             "both_wrong": int((wa & wb).sum()), "only_A": int((wa & ~wb).sum()),
                             "only_B": int((~wa & wb).sum())})
        ov = pd.DataFrame(rows)
        ov.to_csv(out / "error_overlap.csv", index=False)
        md += ["", "## run 간 오답 겹침", "", md_table(ov)]

    (out / "compare.md").write_text("\n".join(md), encoding="utf-8")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_overlay(runs, FIG_DIR / f"{args.tag}_curves.png")
    plot_class_f1(summ, FIG_DIR / f"{args.tag}_class_f1.png")
    print(summ[["run", "gpu", "trainable_params", "best_epoch", "val_macro_f1", "val_acc",
                "train_minus_val_acc_at_best", "total_min"]].to_string(index=False, float_format="%.4f"))
    print(f"→ {out / 'compare.md'}, {FIG_DIR / (args.tag + '_curves.png')}")


# ---------------------------------------------------------------- errors
def need_probs(df: pd.DataFrame):
    if "margin" not in df.columns:
        raise SystemExit("이 run의 val_predictions.csv에는 확률 열이 없습니다(2026-12-04 이전 코드). 다시 학습한 run을 쓰세요.")


def cmd_errors(args):
    r = load_run(Path(args.run))
    df = with_meta(r["pred"], val_meta())
    need_probs(df)
    wrong = df[~df["correct"]].copy()
    wrong["class"] = wrong["label"].map(lambda i: CLASS_NAMES[i])
    wrong["pred_name"] = wrong["pred"].map(lambda i: CLASS_NAMES[i])
    picks = []
    for c in range(len(CLASS_NAMES)):
        w = wrong[wrong["label"] == c]
        hi = w.sort_values("top1_prob", ascending=False).head(args.n).assign(reason="high_conf_wrong")
        lo = w.drop(hi.index).sort_values("margin").head(args.n).assign(reason="low_margin_wrong")
        picks += [hi, lo]
    sel = pd.concat(picks)
    out_csv = r["dir"] / "error_cases.csv"
    sel.reset_index()[["image_id", "class", "pred_name", "top1_prob", "margin", "subcategory", "product_id",
                       "reason"]].to_csv(out_csv, index=False)

    sdir = r["dir"] / "samples"
    sdir.mkdir(exist_ok=True)
    cap = lambda rec: f"{rec['subcategory'][:12]}\n→{rec['pred_name']} {rec['top1_prob']:.2f}"
    for reason in ("high_conf_wrong", "low_margin_wrong"):
        rows = [(f"{CLASS_NAMES[c]}\n({reason.split('_')[0]})", sel[(sel["label"] == c) & (sel["reason"] == reason)])
                for c in range(len(CLASS_NAMES))]
        save_grid(rows, sdir / f"errors_{reason}.jpg", captions=cap, ncol=args.n)
    print(f"오답 {len(wrong)}건 중 {len(sel)}건 선정 → {out_csv}, 그리드 → {sdir}")


# ---------------------------------------------------------------- 조건 태그
def cmd_tag_template(args):
    """표본 = 어느 run에서든 틀린 이미지 전부 + 모든 run에서 맞힌 이미지 중 클래스별 무작위 n장.
    태그는 이미지 속성이라 run과 상관없이 한 번만 붙이고, run별 오류율은 tag-rates에서 run을 골라 계산합니다."""
    meta = val_meta()
    runs = [load_run(Path(d)) for d in args.runs]
    base = with_meta(runs[0]["pred"], meta)[["label", "subcategory"]].copy()
    wrong_any = pd.Series(False, index=base.index)
    for r in runs:
        p = r["pred"]["pred"].reindex(base.index)
        assert p.notna().all(), f"{r['label']}: val 예측이 일부 빠져 있습니다"
        base[f"pred__{r['label']}"] = p.astype(int)
        wrong_any |= p != base["label"]
    parts = [base[wrong_any].assign(group="wrong_any", w_sample=1.0)]
    for c in range(len(CLASS_NAMES)):
        ok = base[~wrong_any & (base["label"] == c)]
        s = ok.sample(n=min(args.n_correct, len(ok)), random_state=SEED)
        parts.append(s.assign(group="correct_all_sample", w_sample=len(ok) / len(s)))
    t = pd.concat(parts).reset_index()
    t = t.sample(frac=1, random_state=SEED).reset_index(drop=True)  # 태깅할 때 정답/오답을 구분하지 못하게 섞음
    t.insert(0, "no", range(len(t)))
    for col in TAG_COLS + ["unsure", "note"]:
        t[col] = ""
    pred_cols = [c for c in t.columns if c.startswith("pred__")]
    out = ANALYSIS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / "condition_tags_template.csv"
    t[["no", "image_id"] + TAG_COLS + ["unsure", "note", "group", "w_sample", "label", "subcategory"] + pred_cols] \
        .to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 태깅용 시트: 20장씩, 큰 셀, 번호만 표시(정답·예측 없음). 사진이 들어가므로 Git 제외 폴더에 저장
    sdir = ROOT / "outputs" / "samples" / "tagging" / args.tag
    sdir.mkdir(parents=True, exist_ok=True)
    paths = meta["image_path"]
    for k in range(0, len(t), 20):
        save_sheet(t.iloc[k:k + 20], paths, sdir / f"sheet_{k // 20 + 1:02d}.jpg")
    print(f"태깅 표본 {len(t)}장(오답 합집합 {int((t['group'] == 'wrong_any').sum())}) → {out_csv}\n시트 → {sdir}")


def save_sheet(chunk: pd.DataFrame, paths: pd.Series, out: Path, labels: dict | None = None, cell=(240, 320)):
    """5열 × 4행 시트. labels: no → 아래 띠에 쓸 문자열(검토용)."""
    from PIL import Image, ImageDraw

    from scripts.eda import letterbox
    from src.data import DATA_ROOT
    W, H = cell
    band = 22 if labels else 0
    rows = (len(chunk) + 4) // 5
    sheet = Image.new("RGB", (5 * W, rows * (H + 20 + band)), "white")
    d = ImageDraw.Draw(sheet)
    for k, (_, r) in enumerate(chunk.iterrows()):
        x, y = (k % 5) * W, (k // 5) * (H + 20 + band)
        sheet.paste(letterbox(DATA_ROOT / paths[r["image_id"]], cell), (x, y + 20))
        d.text((x + 4, y + 3), f"#{r['no']}", fill="black")
        if labels:
            txt, warn = labels[r["no"]]
            d.rectangle((x, y + 20 + H, x + W - 2, y + 20 + H + band), fill=(255, 235, 180) if warn else (225, 238, 255))
            d.text((x + 4, y + 20 + H + 5), txt, fill="black")
    sheet.save(out, quality=92)


def cmd_tag_review(args):
    """태그가 채워진 csv → 검토용 시트(사진 아래 태그 표시, 애매한 것은 노란 띠). unsure만 모은 시트도 만듭니다."""
    t = pd.read_csv(args.tags, encoding="utf-8-sig").fillna({"unsure": "", "note": ""})
    paths = val_meta()["image_path"]
    lab = {r["no"]: (f"#{r['no']} cut{int(r['cut'])} bg{int(r['bg_complex'])} worn{int(r['worn'])} "
                     f"oth{int(r['other_garment'])}" + (f" ?{r['unsure']}" if r["unsure"] else ""), bool(r["unsure"]))
           for _, r in t.iterrows()}
    sdir = Path(args.tags).parent if args.out is None else Path(args.out)
    sdir.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(t), 20):
        save_sheet(t.iloc[k:k + 20], paths, sdir / f"review_{k // 20 + 1:02d}.jpg", lab)
    u = t[t["unsure"] != ""]
    for k in range(0, len(u), 20):
        save_sheet(u.iloc[k:k + 20], paths, sdir / f"review_unsure_{k // 20 + 1:02d}.jpg", lab)
    print(f"검토 시트 {(len(t) + 19) // 20}장, 애매 {len(u)}장 → {sdir}")


def cmd_tag_rates(args):
    """run 하나를 골라 조건별 오류율을 추정합니다.
    가중치: 오답 합집합의 이미지는 전부 봤으므로 1, '모든 run 정답' 표본은 w_sample.
    --strict: unsure에 적힌 태그는 빈 값으로 보고 빼서 다시 계산(민감도 확인)."""
    t = pd.read_csv(args.tags, encoding="utf-8-sig").fillna({"unsure": "", "note": ""})
    col = f"pred__{args.run_label}"
    if col not in t.columns:
        raise SystemExit(f"{col} 열이 없습니다. 가능한 값: {[c[6:] for c in t.columns if c.startswith('pred__')]}")
    t["is_wrong"] = (t[col] != t["label"]).astype(int)
    t["weight"] = np.where(t["group"] == "wrong_any", 1.0, t["w_sample"])
    t["class"] = t["label"].map(lambda i: CLASS_NAMES[i])

    def rates(d: pd.DataFrame) -> dict:
        w = d.loc[d["is_wrong"] == 1, "weight"].sum()
        c = d.loc[d["is_wrong"] == 0, "weight"].sum()
        return {"n_tagged": len(d), "wrong": int(w), "est_images": w + c,
                "est_err_rate": w / (w + c) if w + c else np.nan}

    rows = []
    for tag in TAG_COLS:
        d0 = t[t[tag].notna()]
        if args.strict:
            d0 = d0[~d0["unsure"].str.contains(tag)]
        for v in (0, 1):
            d = d0[d0[tag] == v]
            rows.append({"tag": tag, "value": v, "class": "ALL", **rates(d)})
            for cls, dc in d.groupby("class"):
                rows.append({"tag": tag, "value": v, "class": cls, **rates(dc)})
    res = pd.DataFrame(rows)
    suffix = f"{args.run_label.replace('@', '_').replace('/', '_')}{'_strict' if args.strict else ''}"
    out = Path(args.tags).with_name(f"condition_rates_{suffix}.csv")
    res.to_csv(out, index=False)
    comp = pd.DataFrame({cls: np.average(d[TAG_COLS].astype(float), weights=d["weight"], axis=0)
                         for cls, d in t.dropna(subset=TAG_COLS).groupby("class")}, index=TAG_COLS).T
    comp.to_csv(Path(args.tags).with_name("condition_prevalence_by_class.csv"))
    print(res[res["class"] == "ALL"].to_string(index=False, float_format="%.3f"))
    print("\n클래스별 조건 비율(가중 추정):\n" + comp.to_string(float_format="%.2f"))
    print(f"→ {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--tag", default="step6")
    p = sub.add_parser("errors")
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=10)
    p = sub.add_parser("tag-template")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--tag", default="step6")
    p.add_argument("--n-correct", type=int, default=30)
    p = sub.add_parser("tag-review")
    p.add_argument("--tags", required=True)
    p.add_argument("--out")
    p = sub.add_parser("tag-rates")
    p.add_argument("--tags", required=True)
    p.add_argument("--run-label", required=True, help="예: transfer_full@desktop")
    p.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    {"compare": cmd_compare, "errors": cmd_errors, "tag-template": cmd_tag_template,
     "tag-review": cmd_tag_review, "tag-rates": cmd_tag_rates}[args.cmd](args)


if __name__ == "__main__":
    main()
