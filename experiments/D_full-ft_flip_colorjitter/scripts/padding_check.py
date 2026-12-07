"""STEP 3 Padding 색 선정 근거 (train/val만).

실행: python -m scripts.padding_check

비율 유지 Resize(긴 변 224) + 가운데 Padding을 가정합니다.
- 세로로 긴 이미지(w < h)는 좌우에, 가로로 긴 이미지(w > h)는 상하에 Padding이 붙습니다.
- 이미지마다 "Padding이 맞닿는 가장자리 띠"(짧은 변의 5% 폭, STEP 2 테두리 정의와 같음)의 밝기를 잽니다.
- 후보 색(흰색 255 / 검정 0 / ImageNet mean 회색)과 가장자리 밝기의 차이 = 경계가 얼마나 도드라지는지.

산출물
- outputs/samples/padding/summary.txt
- outputs/samples/padding/grid_padding_compare.jpg : 같은 이미지를 세 가지 색으로 Padding (Git 제외)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "samples" / "padding"
SIZE = 224
BORDER_FRAC = 0.05
WHITE_LEVEL, DARK_LEVEL = 235, 100
IMAGENET_MEAN_RGB = (124, 116, 104)  # (0.485, 0.456, 0.406) × 255
CANDIDATES = {
    "white": 255.0,
    "black": 0.0,
    "mean_gray": float(np.dot(IMAGENET_MEAN_RGB, [0.299, 0.587, 0.114])),  # PIL L 변환과 같은 가중치
}
SEED = 42

_log: list[str] = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _log.append(line)


def edge_stats(path: Path) -> dict:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("RGB").convert("L"), dtype=np.float32)
    h, w = gray.shape
    b = max(1, int(round(min(w, h) * BORDER_FRAC)))
    if w < h:
        side = "left_right"
        edge = np.concatenate([gray[:, :b].ravel(), gray[:, -b:].ravel()])
    elif w > h:
        side = "top_bottom"
        edge = np.concatenate([gray[:b].ravel(), gray[-b:].ravel()])
    else:  # 정사각형: Padding이 붙는 가장자리가 없으므로 값 없음 (집계에서 제외)
        return {"pad_side": "none", "pad_share": 0.0, "edge_mean": np.nan, "edge_white": np.nan, "edge_dark": np.nan}
    return {
        "pad_side": side,
        "pad_share": 1 - min(w, h) / max(w, h),   # 224×224 캔버스에서 Padding이 차지하는 비율
        "edge_mean": float(edge.mean()),
        "edge_white": float((edge >= WHITE_LEVEL).mean()),
        "edge_dark": float((edge < DARK_LEVEL).mean()),
    }


def pad_to_square(path: Path, fill) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        s = SIZE / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (SIZE, SIZE), fill)
    canvas.paste(im, ((SIZE - im.width) // 2, (SIZE - im.height) // 2))
    return canvas


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # 출력을 파일·파이프로 넘겨도 cp949 인코딩 오류가 나지 않게
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_metadata()
    assert (df["split"] != "test").all(), "test 행이 섞였습니다"
    df["cls"] = df["target_id"].map(dict(enumerate(CLASS_NAMES)))
    st = pd.DataFrame([edge_stats(DATA_ROOT / p) for p in df["image_path"]])
    df = pd.concat([df, st], axis=1)
    padded = df[df["pad_side"] != "none"].copy()

    log(f"[0] 대상 train/val {len(df)}장. Padding 위치: " +
        ", ".join(f"{k} {v}" for k, v in df["pad_side"].value_counts().items()))
    log(f"    캔버스 중 Padding 비율: 평균 {df.pad_share.mean():.3f}, 중앙값 {df.pad_share.median():.3f}")

    log(f"\n[1] Padding이 맞닿는 가장자리 띠 (짧은 변 {BORDER_FRAC:.0%} 폭, 밝기 L 0~255)")
    log(f"    {'class':7s} {'n':>5s} {'pad%':>6s} {'edge L 중앙':>10s} {'흰색≥90%':>9s} {'어두움≥50%':>10s}")
    for c, g in [*padded.groupby("cls"), ("ALL", padded)]:
        log(f"    {c:7s} {len(g):5d} {g.pad_share.mean():6.3f} {g.edge_mean.median():10.1f} "
            f"{(g.edge_white >= 0.9).mean():9.3f} {(g.edge_dark >= 0.5).mean():10.3f}")
    log(f"    (흰색≥90%: 가장자리 픽셀의 90% 이상이 L≥{WHITE_LEVEL} / 어두움≥50%: 절반 이상이 L<{DARK_LEVEL})")
    log("    가장자리 평균 밝기 분포 (정사각형 제외 전체):")
    for lo, hi in [(0, 100), (100, 150), (150, 200), (200, 235), (235, 256)]:
        log(f"      {lo:3d}~{hi - 1:3d}: {((padded.edge_mean >= lo) & (padded.edge_mean < hi)).mean():.3f}")

    log("\n[2] 후보 색과 가장자리 밝기 차이 |edge L − pad L| (작을수록 경계가 덜 도드라짐)")
    log(f"    {'후보':10s} {'pad L':>6s} {'전체 중앙':>9s} " + " ".join(f"{c:>7s}" for c in CLASS_NAMES) + f" {'클래스 간 폭':>10s}")
    for name, pl in CANDIDATES.items():
        d = (padded["edge_mean"] - pl).abs()
        per = d.groupby(padded["cls"]).median()
        log(f"    {name:10s} {pl:6.1f} {d.median():9.1f} " + " ".join(f"{per[c]:7.1f}" for c in CLASS_NAMES)
            + f" {per.max() - per.min():10.1f}")
        log(f"    {'':10s} 차이 ≥ 100인 이미지 비율 {(d >= 100).mean():.3f}")
    log("    클래스 간 폭 = 클래스별 중앙값의 최댓값 − 최솟값. 클수록 '경계의 세기' 자체가 클래스마다 달라 단서가 될 여지가 큽니다.")

    # 비교 그리드: 무작위 6장 + 가장자리가 가장 어두운 2장 + 흰 가장자리 비율이 가장 높은 2장 중 무작위 아님(상위)
    rnd = padded.sample(6, random_state=SEED)
    dark = padded.sort_values("edge_mean").head(2)
    pick = pd.concat([rnd, dark])
    fills = {"white": (255, 255, 255), "black": (0, 0, 0), "mean_gray": IMAGENET_MEAN_RGB}
    fig, axes = plt.subplots(3, len(pick), figsize=(len(pick) * 1.6, 3 * 1.8))
    for r, (name, fill) in enumerate(fills.items()):
        for c, rec in enumerate(pick.itertuples()):
            ax = axes[r][c]
            ax.imshow(pad_to_square(DATA_ROOT / rec.image_path, fill))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#888"); s.set_linewidth(0.5)
            if r == 0:
                tag = "dark edge" if c >= 6 else "random"
                ax.set_title(f"{rec.image_id[-6:]} {rec.cls}\n{tag} edgeL {rec.edge_mean:.0f}", fontsize=6)
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
    fig.tight_layout()
    out = OUT_DIR / "grid_padding_compare.jpg"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log(f"\n[3] 비교 그리드 → {out.relative_to(ROOT)} (열: 무작위 6장 seed {SEED} + 가장자리가 가장 어두운 2장)")

    (OUT_DIR / "summary.txt").write_text("\n".join(_log), encoding="utf-8")


if __name__ == "__main__":
    main()
