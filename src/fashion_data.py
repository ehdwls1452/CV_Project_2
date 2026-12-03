"""fashion_data.py — 02_preprocessing에서 정의한 데이터 파이프라인 (03_modeling에서 재사용)"""
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_COLOR = (255, 255, 255)        # 흰색: padding 쪽 테두리의 87%가 흰 배경 (02_preprocessing 1장 측정)
CLASS_NAMES = ["dress", "jacket", "pants", "skirt", "top"]       # target_id 0~4 순서


def load_metadata(data_dir, exclude_train_csv=None):
    """metadata.csv를 읽고 split 컬럼을 보장한다.
    exclude_train_csv가 주어지면 그 목록의 이미지를 train에서만 제외한다 (val/test는 공식 그대로)."""
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    if "split" not in meta.columns:
        meta["split"] = meta["image_path"].str.replace("\\", "/", regex=False).str.split("/").str[1]
    if exclude_train_csv is not None and Path(exclude_train_csv).exists():
        excl = set(pd.read_csv(exclude_train_csv)["image_path"])
        drop = (meta["split"] == "train") & meta["image_path"].isin(excl)
        meta = meta[~drop].reset_index(drop=True)
    return meta


class ResizePad:
    """비율을 유지한 채 긴 변을 size에 맞추고, 남는 영역을 color로 채워 정사각형으로 만든다."""
    def __init__(self, size=IMG_SIZE, color=PAD_COLOR):
        self.size, self.color = size, tuple(color)

    def __call__(self, img):
        return ImageOps.pad(img, (self.size, self.size),
                            method=Image.Resampling.BICUBIC, color=self.color)

    def __repr__(self):
        return f"ResizePad(size={self.size}, color={self.color})"


class RandomCropKeepAspect:
    """[개선 실험 B] 원본 종횡비를 유지한 채 면적의 scale 비율만큼 임의 위치를 잘라낸다 (train 전용).
    가로·세로를 같은 비율(√s)로 줄이므로 옷의 모양(비율)은 바뀌지 않고, '일부만 보이는 사진'만 만들어진다."""
    def __init__(self, scale=(0.6, 1.0)):
        self.scale = tuple(scale)

    def __call__(self, img):
        s = random.uniform(*self.scale)
        w, h = img.size
        cw, ch = max(1, round(w * s ** 0.5)), max(1, round(h * s ** 0.5))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch)
        return img.crop((x, y, x + cw, y + ch))

    def __repr__(self):
        return f"RandomCropKeepAspect(scale={self.scale})"


def build_transforms(train, pad_color=PAD_COLOR, hflip=True, img_size=IMG_SIZE, crop_scale=None):
    t = []
    if train and crop_scale is not None:
        t.append(RandomCropKeepAspect(crop_scale))               # [개선 실험 B] 증강은 train에만
    t.append(ResizePad(img_size, pad_color))                     # [개선 실험 A] 해상도 (기본 224)
    if train and hflip:
        t.append(transforms.RandomHorizontalFlip(p=0.5))      # 증강은 train에만
    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


class FashionDataset(Dataset):
    """image_path로 이미지를 읽고 (이미지 텐서, target_id)를 반환한다.
    카테고리·product_id·경로는 모델 입력에 사용하지 않는다 (데이터 README 지침)."""
    def __init__(self, df, data_dir, transform):
        self.image_paths = df["image_path"].tolist()
        self.paths = [Path(data_dir) / p for p in self.image_paths]
        self.labels = df["target_id"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32          # 작업자마다 다르지만 재현 가능한 시드
    np.random.seed(s)
    random.seed(s)


def build_dataloaders(meta, data_dir, batch_size=64, num_workers=4, seed=42,
                      pad_color=PAD_COLOR, hflip=True, img_size=IMG_SIZE, crop_scale=None):
    loaders = {}
    for split in ["train", "val", "test"]:
        df = meta[meta["split"] == split].reset_index(drop=True)
        is_train = split == "train"
        ds = FashionDataset(df, data_dir, build_transforms(is_train, pad_color, hflip, img_size, crop_scale))
        g = torch.Generator()
        g.manual_seed(seed)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=is_train,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=num_workers > 0,
            worker_init_fn=_worker_init, generator=g,
        )
    return loaders
