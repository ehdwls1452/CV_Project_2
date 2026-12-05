"""STEP 3 품질 점검 (train/val만). data_check.md 5절 수치의 출처.

실행: python -m scripts.quality_check

점검 항목
1. 손상 이미지: PIL verify() + 실제 디코딩, 메타데이터 width/height와 실제 크기 일치
2. 완전 중복: 파일 바이트 MD5가 같은 이미지 묶음 (train 안 / train↔val / 다른 클래스끼리)
3. 육안 확인용 그리드 (판단은 사람이 함, 여기서는 제외하지 않음)
   - 저대비(그레이스케일 표준편차 < 15) 전부, 표준편차 오름차순
   - 높이 200 미만인 dress 전부 (STEP 2 라벨 확인 후보)

산출물 (전부 Git 제외 폴더)
- outputs/samples/quality/summary.txt
- outputs/samples/quality/quality_flags.csv : 이미지별 손상·중복·저대비 표시
- outputs/samples/quality/grid_*.jpg

Test 격리: load_metadata() 기본값으로 train/val만 읽고, test 행이 없는지 assert로 확인합니다.
"""
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image

from scripts.eda import save_grid
from src.data import CLASS_NAMES, DATA_ROOT, load_metadata

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "samples" / "quality"
LOW_CONTRAST = 15.0   # STEP 2와 같은 기준 (data_check.md 4.6)
GRID_N = 60           # 그리드 한 장에 6행 × 10열

_log: list[str] = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _log.append(line)


def inspect(path: Path) -> dict:
    """손상 여부와 픽셀 통계. 실패하면 error에 메시지를 남깁니다."""
    rec = {"md5": None, "error": "", "real_w": np.nan, "real_h": np.nan, "contrast": np.nan, "brightness": np.nan}
    try:
        data = path.read_bytes()
        rec["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            im.verify()                      # 파일 구조 검사
        with Image.open(path) as im:
            im.load()                        # 실제 디코딩
            rec["real_w"], rec["real_h"] = im.size
            gray = np.asarray(im.convert("RGB").convert("L"), dtype=np.float32)
        rec["contrast"] = float(gray.std())
        rec["brightness"] = float(gray.mean())
    except Exception as e:  # noqa: BLE001 - 손상 사유를 그대로 기록
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # 출력을 파일·파이프로 넘겨도 cp949 인코딩 오류가 나지 않게
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_metadata()
    assert (df["split"] != "test").all(), "test 행이 섞였습니다"
    df["cls"] = df["target_id"].map(dict(enumerate(CLASS_NAMES)))
    log(f"[0] 대상: train {int((df.split == 'train').sum())}, val {int((df.split == 'val').sum())} (test 제외)")

    rows = []
    for i, p in enumerate(df["image_path"]):
        rows.append(inspect(DATA_ROOT / p))
        if (i + 1) % 2000 == 0:
            print(f"  inspected {i + 1}/{len(df)}")
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)

    # ---- 1. 손상
    bad = df[df["error"] != ""]
    size_mismatch = df[(df["error"] == "") & ((df["real_w"] != df["width"]) | (df["real_h"] != df["height"]))]
    log(f"\n[1] 손상: 열기·디코딩 실패 {len(bad)}건, 메타데이터 크기와 실제 크기 불일치 {len(size_mismatch)}건")
    for _, r in bad.iterrows():
        log(f"    {r.image_id} ({r.split}, {r.cls}): {r.error}")
    for _, r in size_mismatch.head(20).iterrows():
        log(f"    size {r.image_id}: meta {r.width}x{r.height} / real {int(r.real_w)}x{int(r.real_h)}")

    # ---- 2. 완전 중복 (MD5)
    dup = df[df.duplicated("md5", keep=False) & df["md5"].notna()]
    groups = dup.groupby("md5")
    n_train_val = sum(g["split"].nunique() > 1 for _, g in groups)
    n_cross_cls = sum(g["target_id"].nunique() > 1 for _, g in groups)
    n_cross_prod = sum(g["product_id"].nunique() > 1 for _, g in groups)
    log(f"\n[2] 완전 중복(MD5 동일): {groups.ngroups}묶음 / {len(dup)}장")
    log(f"    train↔val에 걸친 묶음 {n_train_val}, 클래스가 다른 묶음 {n_cross_cls}, product_id가 다른 묶음 {n_cross_prod}")
    for md5, g in list(groups)[:20]:
        log("    " + " | ".join(f"{r.image_id}({r.split},{r.cls},{r.product_id})" for r in g.itertuples()))

    # ---- 3. 육안 확인용 그리드
    blank = df[df["contrast"] < 1]
    low = df[df["contrast"] < LOW_CONTRAST].sort_values("contrast")
    log(f"\n[3] 저대비(표준편차 < {LOW_CONTRAST:g}) {len(low)}장, 그중 거의 단색(표준편차 < 1) {len(blank)}장")
    log("    클래스별: " + ", ".join(f"{c} {n}" for c, n in low["cls"].value_counts().items()))
    log("    split별: " + ", ".join(f"{c} {n}" for c, n in low["split"].value_counts().items()))
    cap = lambda r: f"{r.image_id[-6:]} {r.cls}\n{r.split} sd{r.contrast:.1f}"  # noqa: E731
    for k in range(0, len(low), GRID_N):
        chunk = low.iloc[k:k + GRID_N]
        rows_ = [(f"#{k + j + 1}-", chunk.iloc[j:j + 10]) for j in range(0, len(chunk), 10)]
        out = OUT_DIR / f"grid_lowcontrast_{k // GRID_N + 1}.jpg"
        save_grid(rows_, out, captions=cap)
        log(f"    → {out.relative_to(ROOT)}")

    short_dress = df[(df["target_id"] == 0) & (df["real_h"] < 200)].sort_values("product_id")
    cap2 = lambda r: f"{r.image_id[-6:]} {r.split}\n{r.subcategory[:14]} {int(r.real_w)}x{int(r.real_h)}"  # noqa: E731
    out = OUT_DIR / "grid_short_dress.jpg"
    save_grid([("dress h<200", short_dress)], out, captions=cap2)
    log(f"\n[4] 높이 200 미만 dress {len(short_dress)}장 → {out.relative_to(ROOT)}")
    for r in short_dress.itertuples():
        log(f"    {r.image_id} ({r.split}, {r.subcategory}, product {r.product_id}, {int(r.real_w)}x{int(r.real_h)})")

    # ---- 저장
    df["is_bad"] = df["error"] != ""
    df["is_exact_dup"] = df["md5"].isin(dup["md5"])
    df["is_low_contrast"] = df["contrast"] < LOW_CONTRAST
    cols = ["image_id", "split", "cls", "subcategory", "product_id", "real_w", "real_h", "brightness", "contrast",
            "md5", "error", "is_bad", "is_exact_dup", "is_low_contrast"]
    df[cols].to_csv(OUT_DIR / "quality_flags.csv", index=False)
    (OUT_DIR / "summary.txt").write_text("\n".join(_log), encoding="utf-8")


if __name__ == "__main__":
    main()
