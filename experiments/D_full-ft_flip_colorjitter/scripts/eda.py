"""STEP 2 EDA (train/val만). data_check.md 4절 수치의 출처.

실행: python -m scripts.eda

산출물
- outputs/figures/eda_*.png          : 사진이 없는 분포 그림 (커밋)
- outputs/samples/eda/*.jpg          : 데이터셋 사진 그리드 (Git 제외)
- outputs/samples/eda/image_stats.csv: 이미지별 픽셀 통계 (Git 제외)
- outputs/samples/eda/summary.txt    : 화면에 출력한 요약과 같은 내용

Test 격리: load_metadata() 기본값으로 train/val만 읽고, test 행이 없는지 assert로 확인합니다.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
SAMPLE_DIR = ROOT / "outputs" / "samples" / "eda"
BORDER_FRAC = 0.05   # 테두리 폭 = 짧은 변의 5%
WHITE_LEVEL = 235    # 테두리 픽셀이 이 밝기(L) 이상이면 "흰색"으로 셈
WHITE_BG_SHARE = 0.9  # 테두리의 90% 이상이 흰색이면 "흰 배경" 대리 지표 = 1

# README 1.3 혼동 쌍 (subcategory 기준 가설)
CONFUSION_PAIRS = [
    ("top-dress", ["blouses", "long_sleeved_tops", "mini_and_short_dresses"]),
    ("pants-skirt", ["wide-leg_and_palazzo_pants", "maxi_skirts"]),
    ("top-jacket", ["sleeveless_and_tank_tops", "shirts", "waistcoats_and_gilets", "casual_jackets"]),
]

_log_lines: list[str] = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _log_lines.append(line)


# ---------------------------------------------------------------- 픽셀 통계
def image_stats(path: Path) -> dict:
    with Image.open(path) as im:
        mode = im.mode
        w, h = im.size
        gray = np.asarray(im.convert("RGB").convert("L"), dtype=np.float32)
    b = max(1, int(round(min(w, h) * BORDER_FRAC)))
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[b:-b, :b].ravel(), gray[b:-b, -b:].ravel()])
    return {
        "mode": mode,
        "real_w": w,
        "real_h": h,
        "brightness": gray.mean(),
        "contrast": gray.std(),
        "border_mean": border.mean(),
        "border_std": border.std(),
        "border_white": (border >= WHITE_LEVEL).mean(),
    }


def compute_stats(df: pd.DataFrame) -> pd.DataFrame:
    cache = SAMPLE_DIR / "image_stats.csv"
    if cache.exists():
        st = pd.read_csv(cache)
        if len(st) == len(df) and set(st["image_id"]) == set(df["image_id"]):
            return df.merge(st, on="image_id")
    rows = []
    for i, (iid, p) in enumerate(zip(df["image_id"], df["image_path"])):
        rows.append({"image_id": iid, **image_stats(DATA_ROOT / p)})
        if (i + 1) % 2000 == 0:
            print(f"  pixel stats {i + 1}/{len(df)}")
    st = pd.DataFrame(rows)
    st.to_csv(cache, index=False)
    return df.merge(st, on="image_id")


# ---------------------------------------------------------------- 그리드
def letterbox(path: Path, cell=(120, 160)) -> Image.Image:
    """비율 유지 축소 + 회색 패딩 (그리드 표시용, 학습 전처리와 무관)."""
    cw, ch = cell
    with Image.open(path) as im:
        im = im.convert("RGB")
        s = min(cw / im.width, ch / im.height)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
    canvas = Image.new("RGB", cell, (128, 128, 128))
    canvas.paste(im, ((cw - im.width) // 2, (ch - im.height) // 2))
    return canvas


def save_grid(rows: list[tuple[str, pd.DataFrame]], out: Path, captions=None, ncol=10):
    """rows: [(행 제목, 해당 행 이미지 df)] → 한 장의 그리드. captions: df -> 셀별 문자열."""
    nrow = len(rows)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.25, nrow * 1.75), squeeze=False)
    for r, (title, sub) in enumerate(rows):
        for c in range(ncol):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(sub):
                rec = sub.iloc[c]
                ax.imshow(letterbox(DATA_ROOT / rec["image_path"]))
                if captions is not None:
                    ax.set_title(captions(rec), fontsize=6)
        axes[r][0].text(-0.08, 0.5, title, transform=axes[r][0].transAxes, ha="right", va="center", fontsize=7)
    fig.tight_layout()
    fig.subplots_adjust(left=0.16)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def sample(df, n, seed=SEED):
    return df.sample(n=min(n, len(df)), random_state=seed)


# ---------------------------------------------------------------- main
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_metadata()
    assert (df["split"] != "test").all() and not df["image_path"].str.contains("test/").any()
    df["cls"] = df["target_id"].map(dict(enumerate(CLASS_NAMES)))
    df["aspect"] = df["width"] / df["height"]
    log("rows", len(df), df["split"].value_counts().to_dict())

    # 1. 이미지-메타데이터 대응 + 픽셀 통계 (전수)
    df = compute_stats(df)
    mism = df[(df["width"] != df["real_w"]) | (df["height"] != df["real_h"])]
    log("\n[1] CSV width/height vs 실제 파일 불일치:", len(mism))
    log("mode 분포:", df["mode"].value_counts().to_dict())
    log("mode x split:", df.groupby(["split", "mode"]).size().to_dict())

    # 2. 클래스 불균형
    img = df.groupby(["split", "cls"]).size().unstack(0)
    prod = df.groupby(["split", "cls"])["product_id"].nunique().unstack(0)
    log("\n[2] 클래스별 이미지 수\n" + img.to_string())
    log("클래스별 상품 수\n" + prod.to_string())
    for s in ["train", "val"]:
        log(f"{s} 최대/최소 비율: {img[s].max() / img[s].min():.3f}")
    ipp = df.groupby(["cls", "product_id"]).size().groupby("cls").mean()
    log("클래스별 상품당 평균 이미지 수:", ipp.round(3).to_dict())

    # 3. 해상도·종횡비 (클래스별)
    q = lambda s: f"{s.quantile(.25):.2f} / {s.median():.2f} / {s.quantile(.75):.2f}"
    log("\n[3] 클래스별 Q1/중앙값/Q3")
    for c in CLASS_NAMES:
        g = df[df["cls"] == c]
        log(f"{c:7s} w {q(g['width'])} | h {q(g['height'])} | aspect {q(g['aspect'])}"
            f" | 가로>세로 {(g['aspect'] > 1).mean():.3f} | h=384 {(g['height'] == 384).mean():.3f}"
            f" | w=384 {(g['width'] == 384).mean():.3f}")
    log(f"전체 가로>세로 비율: {(df['aspect'] > 1).mean():.3f}, max(w,h)=384 비율: {(df[['width', 'height']].max(axis=1) == 384).mean():.3f}")
    small = df[df[["width", "height"]].min(axis=1) < 100]
    log(f"짧은 변 < 100px: {len(small)}장", small["cls"].value_counts().to_dict())

    # 4. 밝기·배경 대리 지표 (클래스별)
    log("\n[4] 클래스별 평균 (밝기 0~255)")
    agg = df.groupby("cls")[["brightness", "contrast", "border_mean", "border_std", "border_white"]].mean()
    agg["white_bg_share"] = df.assign(wb=df["border_white"] >= WHITE_BG_SHARE).groupby("cls")["wb"].mean()
    log(agg.round(3).to_string())
    g = df.groupby("cls")["brightness"]
    log("클래스별 밝기 중앙값 / 밝음(>=200) 비율 / 어두움(<100) 비율\n" + pd.DataFrame({
        "median": g.median(), "bright>=200": g.apply(lambda s: (s >= 200).mean()),
        "dark<100": g.apply(lambda s: (s < 100).mean())}).round(3).to_string())
    log(f"전체 흰 배경 대리 지표(테두리 {WHITE_BG_SHARE:.0%} 이상 흰색) 비율: {(df['border_white'] >= WHITE_BG_SHARE).mean():.3f}")
    log("흰 배경 대리 지표 x split:", df.assign(wb=df["border_white"] >= WHITE_BG_SHARE).groupby("split")["wb"].mean().round(3).to_dict())

    # 5. subcategory별 흰 배경 비율과 종횡비 (혼동 쌍 확인 보조)
    sub = df.groupby(["cls", "subcategory"]).agg(
        n=("image_id", "size"), aspect_med=("aspect", "median"),
        white_bg=("border_white", lambda s: (s >= WHITE_BG_SHARE).mean()), brightness=("brightness", "mean"))
    log("\n[5] subcategory별\n" + sub.round(3).to_string())

    # ---------------- 분포 그림 (사진 없음 → outputs/figures)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col, title in zip(axes, ["aspect", "height", "width"], ["aspect (w/h)", "height (px)", "width (px)"]):
        ax.boxplot([df.loc[df["cls"] == c, col] for c in CLASS_NAMES], showfliers=False)
        ax.set_xticks(range(1, 6), CLASS_NAMES)
        ax.set_title(title)
    fig.suptitle("train/val, class-wise size distribution (outliers hidden)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_size_by_class.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for c in CLASS_NAMES:
        g = df[df["cls"] == c]
        axes[0].hist(g["brightness"], bins=40, histtype="step", label=c)
        axes[1].hist(g["border_white"], bins=20, histtype="step", label=c)
    axes[0].set_title("mean brightness (L)")
    axes[1].set_title(f"border white share (L>={WHITE_LEVEL})")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_brightness_by_class.png", dpi=120)
    plt.close(fig)

    # ---------------- 사진 그리드 (→ outputs/samples/eda, Git 제외)
    save_grid([(c, sample(df[df["cls"] == c], 10)) for c in CLASS_NAMES], SAMPLE_DIR / "grid_class.jpg")

    for c in CLASS_NAMES:
        subs = sorted(df.loc[df["cls"] == c, "subcategory"].unique())
        save_grid([(s, sample(df[df["subcategory"] == s], 10)) for s in subs], SAMPLE_DIR / f"grid_sub_{c}.jpg")

    for name, subs in CONFUSION_PAIRS:
        save_grid([(s, sample(df[df["subcategory"] == s], 10, seed=SEED + 1)) for s in subs],
                  SAMPLE_DIR / f"grid_pair_{name}.jpg")

    cap_ar = lambda r: f"{r['cls']} {int(r['width'])}x{int(r['height'])}"
    save_grid([
        ("aspect lowest", df.nsmallest(10, "aspect")),
        ("aspect highest", df.nlargest(10, "aspect")),
        ("aspect > 1 (rand)", sample(df[df["aspect"] > 1], 10)),
        ("short side min", df.assign(m=df[["width", "height"]].min(axis=1)).nsmallest(10, "m")),
        ("dress h<200", sample(df[(df["cls"] == "dress") & (df["height"] < 200)], 10)),
    ], SAMPLE_DIR / "grid_crop_suspects.jpg", captions=cap_ar)

    cap_bw = lambda r: f"{r['cls']} bw={r['border_white']:.2f}"
    wb = df["border_white"] >= WHITE_BG_SHARE
    save_grid([(f"{c} white", sample(df[(df["cls"] == c) & wb], 8)) for c in CLASS_NAMES]
              + [(f"{c} non-white", sample(df[(df["cls"] == c) & ~wb], 8)) for c in CLASS_NAMES],
              SAMPLE_DIR / "grid_background.jpg", captions=cap_bw, ncol=8)

    # 대리 지표 검증용 무작위 표본 (사람이 착용/단독을 눈으로 셈)
    check = sample(df, 60, seed=SEED + 2).reset_index(drop=True)
    check.to_csv(SAMPLE_DIR / "bg_check_sample.csv", index=False)
    cap_idx = lambda r: f"#{r.name} bw={r['border_white']:.2f}"
    save_grid([(f"{i * 10}-{i * 10 + 9}", check.iloc[i * 10:(i + 1) * 10]) for i in range(6)],
              SAMPLE_DIR / "grid_bg_check.jpg", captions=cap_idx)
    # 같은 표본을 크게 (20장씩 3장) — 착용/단독 육안 판단용
    cw, chh = 180, 240
    for part in range(3):
        canvas = Image.new("RGB", (cw * 10, chh * 2), (255, 255, 255))
        for k, (i, r) in enumerate(check.iloc[part * 20:(part + 1) * 20].iterrows()):
            x, y = (k % 10) * cw, (k // 10) * chh
            canvas.paste(letterbox(DATA_ROOT / r["image_path"], (cw - 6, chh - 20)), (x + 3, y + 18))
            ImageDraw.Draw(canvas).text((x + 5, y + 3), f"#{i}", fill=(255, 0, 0))
        canvas.save(SAMPLE_DIR / f"grid_bg_check_big{part}.jpg", quality=90)

    (SAMPLE_DIR / "summary.txt").write_text("\n".join(_log_lines), encoding="utf-8")
    log("\nsaved:", FIG_DIR.relative_to(ROOT), SAMPLE_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
