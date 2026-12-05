"""STEP 8: 크기 조정 방식 비교용 예시 그리드 (Val만, 사진이 들어가므로 Git 제외 폴더에 저장).

실행: python -m scripts.resize_examples [--n 5]
- 클래스별 1장씩, 종횡비가 클래스 Train 중앙값 근처인 Val 이미지를 고릅니다(seed 42). 마지막 칸은 가로>세로 이미지가 있으면 그것으로 바꿉니다.
- 각 칸: 원본 / 기준(비율 유지 + 흰색 Padding) / 강제 Resize(224×224)
- 저장: outputs/samples/step8_resize/resize_examples.jpg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata
from src.transforms import SIZE, resize_step

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "samples" / "step8_resize"
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    df = load_metadata()
    df["aspect"] = df["width"] / df["height"]
    med = df[df["split"] == "train"].groupby("target_id")["aspect"].median()
    val = df[df["split"] == "val"]
    rng = np.random.default_rng(SEED)
    picks = []
    for c in range(len(CLASS_NAMES))[: args.n]:
        g = val[val["target_id"] == c]
        near = g.iloc[(g["aspect"] - med[c]).abs().argsort()[:20]]
        picks.append(near.iloc[rng.integers(len(near))])
    wide = val[val["aspect"] > 1.2]
    if len(wide):
        picks[-1] = wide.iloc[rng.integers(len(wide))]

    pad, square = resize_step("pad"), resize_step("square")
    cell, label_h = SIZE, 22
    canvas = Image.new("RGB", (3 * cell + 40, len(picks) * (cell + label_h) + 30), "white")
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(["original (fit)", "pad (baseline)", "square (STEP 8)"]):
        d.text((j * (cell + 20) + 5, 8), t, fill="black")
    for i, r in enumerate(picks):
        with Image.open(DATA_ROOT / r["image_path"]) as im:
            im = im.convert("RGB")
            s = min(cell / im.width, cell / im.height)
            orig = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
            ims = [orig, pad(im), square(im)]
        y = 30 + i * (cell + label_h)
        for j, x in enumerate(ims):
            x0 = j * (cell + 20)
            canvas.paste(x, (x0 + (cell - x.width) // 2, y))
            d.rectangle([x0, y, x0 + cell - 1, y + cell - 1], outline=(200, 200, 200))
        d.text((5, y + cell + 4),
               f"{CLASS_NAMES[r['target_id']]}  {int(r['width'])}x{int(r['height'])}  aspect {r['aspect']:.2f}"
               f"  -> square: width x{SIZE / (SIZE * r['aspect'] if r['aspect'] < 1 else SIZE) :.2f}"
               if r["aspect"] < 1 else
               f"{CLASS_NAMES[r['target_id']]}  {int(r['width'])}x{int(r['height'])}  aspect {r['aspect']:.2f}"
               f"  -> square: height x{r['aspect']:.2f}", fill="black")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "resize_examples.jpg"
    canvas.save(out, quality=90)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
