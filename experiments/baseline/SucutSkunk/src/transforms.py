"""STEP 3: 전처리와 증강.

- 공통: 비율 유지 Resize(긴 변 224) + 가운데 흰색 Padding → 224×224
  - ResNet18_Weights.DEFAULT에서는 mean/std만 가져옴. CenterCrop 금지 (밑단·목선 손실, 1장 1강)
  - Padding 색 흰색(255): Padding이 붙는 가장자리 밝기 중앙값 215.6 → 경계가 가장 덜 도드라짐
    (근거: scripts/padding_check.py, decisions.md 2026-12-03)
- Train 전용 증강: HorizontalFlip, 약한 ColorJitter
  - 증강을 Padding보다 먼저 적용합니다. ColorJitter를 Padding 뒤에 두면 여백도 밝기가 바뀌어
    흰색이 아니게 되고, 여백 색이 이미지마다 달라집니다.
- Val/Test: 고정 전처리 (증강 없음)
- STEP 8 비교 실험용: resize="square"는 비율을 무시하고 224×224로 강제 Resize합니다(규칙.md ⚠️, 비교 실험으로만).
  기본값은 "pad"이고, 기존 run 재현에는 영향이 없습니다.
- STEP 8 실험 2용: aug["crop_scale"]=[0.85, 1.0]이면 Train에만 약한 Crop(규칙.md ⚠️, scale ≥ 0.85)을 넣습니다.
  원본 종횡비를 유지한 채 면적 비율 s만큼 무작위 위치에서 잘라냅니다(한 변은 최대 √0.85 ≈ 92%까지 줄어듦).
  잘라낸 뒤 ResizePad를 거치므로 종횡비 왜곡은 없습니다. 키가 없으면 기존과 똑같습니다.
- STEP 8 추가 분석용: aug["rotation_deg"]=d이면 Train에만 ±d° 무작위 회전(규칙.md ⚠️ 작은 회전, d ≤ 10),
  aug["grayscale_p"]=p이면 확률 p로 회색조(규칙.md ⚠️ RandomGrayscale)를 넣습니다. 회전은 모서리를 자르지 않도록
  expand=True로 캔버스를 키우고 빈 곳은 Padding과 같은 흰색으로 채운 뒤 ResizePad를 거칩니다(Val 변형 검사와 같은 방식).
  키가 없으면 기존과 똑같습니다.
"""
from torchvision import transforms
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as F
from PIL import Image

SIZE = 224
PAD_FILL = (255, 255, 255)
_meta = ResNet18_Weights.DEFAULT.transforms()
IMAGENET_MEAN = list(_meta.mean)  # [0.485, 0.456, 0.406]
IMAGENET_STD = list(_meta.std)    # [0.229, 0.224, 0.225]

# 기본 증강 설정. config로 덮어쓸 수 있고, 실험마다 바꾼 값을 기록합니다.
DEFAULT_AUG = {
    "hflip_p": 0.5,
    "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1, "hue": 0.0},
}


class ResizePad:
    """긴 변을 size에 맞춰 비율 유지 축소 후, 남는 쪽을 가운데 정렬로 채웁니다. 이미지는 잘리지 않습니다."""

    def __init__(self, size: int = SIZE, fill=PAD_FILL):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        return F.pad(img, [left, top, self.size - nw - left, self.size - nh - top], fill=self.fill)

    def __repr__(self) -> str:
        return f"ResizePad(size={self.size}, fill={self.fill})"


class RandomCropKeepAspect:
    """면적 비율 s ~ U(scale)로, 원본 종횡비를 유지한 채 무작위 위치를 잘라냅니다. 출력 크기는 원본보다 작고 Resize는 하지 않습니다."""

    def __init__(self, scale=(0.85, 1.0)):
        lo, hi = scale
        if not (0.85 <= lo <= hi <= 1.0):
            raise ValueError(f"약한 Crop만 허용합니다(0.85 ≤ scale ≤ 1.0, 규칙.md): {scale}")
        self.scale = (lo, hi)

    def __call__(self, img: Image.Image) -> Image.Image:
        import random

        w, h = img.size
        side = random.uniform(*self.scale) ** 0.5
        cw, ch = max(1, round(w * side)), max(1, round(h * side))
        left, top = random.randint(0, w - cw), random.randint(0, h - ch)
        return img.crop((left, top, left + cw, top + ch))

    def __repr__(self) -> str:
        return f"RandomCropKeepAspect(scale={self.scale})"


RESIZE_MODES = ("pad", "square")


def resize_step(mode: str = "pad"):
    """pad: 비율 유지 Resize + 흰색 Padding (기본값) / square: 224×224 강제 Resize (종횡비 왜곡, 비교 실험용)."""
    if mode == "pad":
        return ResizePad(SIZE, PAD_FILL)
    if mode == "square":
        return transforms.Resize((SIZE, SIZE), interpolation=transforms.InterpolationMode.BILINEAR)
    raise ValueError(f"resize는 {RESIZE_MODES} 중 하나여야 합니다: {mode}")


def build_transform(train: bool, aug: dict | None = None, resize: str = "pad") -> transforms.Compose:
    """train=True면 증강 포함. aug=None이면 DEFAULT_AUG. resize는 Train/Val에 똑같이 적용합니다."""
    steps = []
    if train:
        aug = DEFAULT_AUG if aug is None else aug
        if aug.get("crop_scale"):
            steps.append(RandomCropKeepAspect(tuple(aug["crop_scale"])))
        if aug.get("hflip_p", 0) > 0:
            steps.append(transforms.RandomHorizontalFlip(aug["hflip_p"]))
        if aug.get("color_jitter"):
            steps.append(transforms.ColorJitter(**aug["color_jitter"]))
        if aug.get("grayscale_p", 0) > 0:
            steps.append(transforms.RandomGrayscale(aug["grayscale_p"]))
        if aug.get("rotation_deg", 0) > 0:
            if aug["rotation_deg"] > 10:
                raise ValueError(f"작은 회전만 허용합니다(≤ 10°, 규칙.md): {aug['rotation_deg']}")
            steps.append(transforms.RandomRotation(aug["rotation_deg"], interpolation=transforms.InterpolationMode.BILINEAR,
                                                   expand=True, fill=list(PAD_FILL)))
    steps += [
        resize_step(resize),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def denormalize(x):
    """시각화용: 정규화된 텐서(C,H,W) → 0~1."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)
