"""STEP 3: CSV 기반 torch Dataset.

- 입력: load_metadata()가 반환한 DataFrame의 image_path로 연 이미지, 라벨: target_id
- category, subcategory, product_id, 경로는 모델 입력에 쓰지 않습니다. __getitem__은 (이미지, 라벨)만 반환합니다.
- 분석용 ID(image_id)는 self.image_ids에 순서대로 두고, DataLoader를 shuffle=False로 돌려 예측과 맞춥니다.
- test 행이 들어 있으면 allow_test=True일 때만 만들 수 있습니다 (Test 격리, scripts/final_test.py 전용).
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.data import DATA_ROOT


class FashionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None, root: Path = DATA_ROOT, allow_test: bool = False):
        if not allow_test and (df["split"] == "test").any():
            raise ValueError("test 행이 포함돼 있습니다. 최종 평가(scripts/final_test.py)에서만 allow_test=True로 만드세요.")
        df = df.reset_index(drop=True)
        self.root = Path(root)
        self.paths = df["image_path"].tolist()
        self.labels = df["target_id"].astype(int).tolist()
        self.image_ids = df["image_id"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.paths[i]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]
