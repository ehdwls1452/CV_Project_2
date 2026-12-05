"""STEP 8 실험 2 사전 확인: 약한 Crop(scale 0.85~1)에서 밑단·소매가 남는지 그리드로 봅니다 (train만).

실행: python -m scripts.crop_check

규칙.md ⚠️ 조건 "밑단·소매가 남는지 직접 확인"을 위한 스크립트입니다.
- 대상: 클래스별 무작위 2장(seed 42) = 10장. Train 이미지만 씁니다.
- 열: 원본(ResizePad) | 최악: 위쪽 정렬(아래 8% 잘림) | 최악: 아래쪽 정렬(위 8% 잘림)
       | 최악: 왼쪽 정렬(오른쪽 8% 잘림) | 실제 Train 변환 3회(Crop + Flip + ColorJitter)
- 최악 열은 scale=0.85(한 변 92.2%)에서 한쪽 끝에 붙여 자른 경우로, 한 방향으로 잘리는 최대량입니다.

산출물: outputs/samples/crop_check/grid_crop.jpg (사진 포함, Git 제외)
"""
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata
from src.transforms import ResizePad, build_transform, denormalize

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "samples" / "crop_check"
SEED = 42
PER_CLASS = 2
N_AUG = 3
MIN_SIDE = 0.85 ** 0.5


def fixed_crop(img: Image.Image, where: str) -> Image.Image:
    w, h = img.size
    cw, ch = round(w * MIN_SIDE), round(h * MIN_SIDE)
    cx = (w - cw) // 2
    cy = (h - ch) // 2
    box = {"top": (cx, 0), "bottom": (cx, h - ch), "left": (0, cy)}[where]
    return img.crop((box[0], box[1], box[0] + cw, box[1] + ch))


def main():
    cfg = json.loads((ROOT / "configs" / "transfer_full_crop.json").read_text(encoding="utf-8"))
    df = load_metadata()
    train = df[df["split"] == "train"]
    picks = train.groupby("target_id").sample(PER_CLASS, random_state=SEED)
    pad = ResizePad()
    tf = build_transform(True, cfg["aug"])
    random.seed(SEED)
    torch.manual_seed(SEED)

    cols = ["original", "worst: hem side cut", "worst: top cut", "worst: right cut"] + [f"train aug {i+1}" for i in range(N_AUG)]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.0 * len(cols), 2.1 * len(picks)))
    for r, (_, row) in enumerate(picks.iterrows()):
        img = Image.open(DATA_ROOT / row["image_path"]).convert("RGB")
        ims = [pad(img), pad(fixed_crop(img, "top")), pad(fixed_crop(img, "bottom")), pad(fixed_crop(img, "left"))]
        ims += [denormalize(tf(img)).permute(1, 2, 0).numpy() for _ in range(N_AUG)]
        for c, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{CLASS_NAMES[row['target_id']]}\n{img.size[0]}x{img.size[1]}", fontsize=8)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "grid_crop.jpg", dpi=90)
    print(f"→ {OUT_DIR / 'grid_crop.jpg'}")


if __name__ == "__main__":
    main()
