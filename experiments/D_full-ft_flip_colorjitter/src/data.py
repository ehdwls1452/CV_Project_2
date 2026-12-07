"""metadata.csv 로딩. test 행은 include_test=True일 때만 반환합니다 (CLAUDE.md Test 격리)."""
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(__file__).resolve().parent.parent / "fashion_dataset"
CLASS_NAMES = ["dress", "jacket", "pants", "skirt", "top"]  # target_id 0~4


def load_metadata(root: Path = DATA_ROOT, include_test: bool = False) -> pd.DataFrame:
    df = pd.read_csv(root / "metadata.csv", encoding="utf-8-sig")
    if not include_test:
        df = df[df["split"] != "test"].reset_index(drop=True)
    return df
