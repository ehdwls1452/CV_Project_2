"""STEP 8 추가 분석 (1): Val 변형 강건성 검사. 분석 전용 — 모델 선택·튜닝에 쓰지 않습니다 (규칙.md).

학습된 체크포인트(best.pt)에 Val 이미지를 일부러 바꿔 넣고, 변형 전과 비교합니다.
- 지표: Macro F1·Accuracy 변화, 예측이 바뀐 비율, 클래스별 F1 변화, 혼동 쌍(정답→예측) 수 변화
- 변형은 원본 PIL 이미지에 먼저 적용한 뒤 기존 eval 전처리(비율 유지 Resize + 흰색 Padding, ImageNet 정규화)를
  그대로 거칩니다. 학습 증강과 같은 순서라 여백은 흰색으로 유지됩니다.
- Test는 읽지 않습니다 (load_metadata 기본값 = train/val, 여기서는 val만).

실행:
  # 확인 그리드 (클래스별 Val 1장 × 모든 변형, 사진 포함 → outputs/samples/, Git 제외)
  python -m scripts.robustness_check --grid
  # 검사 (run 폴더의 best.pt를 씀. 변형마다 이미지를 한 번만 읽고 여러 모델에 같이 넣음)
  python -m scripts.robustness_check --runs outputs/runs/<run1> outputs/runs/<run2> ... --out outputs/analysis/<name>
산출물 (--out):
  summary.csv        run × 변형: macro_f1, acc, Δ, 예측 바뀐 비율, 클래스별 F1과 Δ
  pairs.csv          run × 변형 × (정답, 예측) 오답 수와 변형 전 대비 Δ
  predictions.csv.gz run × 변형 × 이미지: 예측, top1 확률, 정답 확률 (3번 분석 등 재사용)
  check.csv          변형 없음(none) 예측이 run의 val_predictions.csv와 일치하는 비율 (스크립트 검증)
  env.json           GPU, 라이브러리 버전, 변형 설정
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from src.data import CLASS_NAMES, load_metadata
from src.dataset import FashionDataset
from src.model import build_model
from src.transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
WHITE = (255, 255, 255)

# 변형 목록. 강도는 확인 그리드를 보고 확정합니다 (decisions.md 실험 전 기록).
VARIANTS = {
    "none": ("none", None),
    "bright_-0.4": ("brightness", 0.6),
    "bright_-0.2": ("brightness", 0.8),
    "bright_+0.2": ("brightness", 1.2),
    "bright_+0.4": ("brightness", 1.4),
    "hflip": ("hflip", None),
    "crop_0.85": ("center_crop_area", 0.85),
    "rot_-10": ("rotate", -10),
    "rot_-5": ("rotate", -5),
    "rot_+5": ("rotate", 5),
    "rot_+10": ("rotate", 10),
    "gray": ("grayscale", None),
    "slic_coarse": ("slic", 200),  # 실루엣은 대체로 남고 무늬는 사라짐 (50·100은 다리·소매가 배경과 합쳐져 실루엣까지 무너짐)
    "slic_fine": ("slic", 800),  # 실루엣 거의 유지, 굵은 무늬 일부 남음
}
SLIC_COMPACTNESS = 10


class Variant:
    """PIL → PIL 변형. DataLoader 워커에서 pickle되도록 모듈 수준 클래스로 둡니다."""

    def __init__(self, name: str):
        self.name = name
        self.kind, self.param = VARIANTS[name]

    def __call__(self, img: Image.Image) -> Image.Image:
        k, p = self.kind, self.param
        if k == "none":
            return img
        if k == "brightness":  # ColorJitter(brightness)와 같은 곱셈 방식. 값 ±0.2는 0.8/1.2배
            return F.adjust_brightness(img, p)
        if k == "hflip":
            return F.hflip(img)
        if k == "center_crop_area":  # 원본 종횡비 유지, 면적 비율 p만큼 가운데를 잘라냄 (학습 실험 2의 약한 Crop과 같은 크기, 위치만 고정)
            w, h = img.size
            s = p ** 0.5
            cw, ch = max(1, round(w * s)), max(1, round(h * s))
            left, top = (w - cw) // 2, (h - ch) // 2
            return img.crop((left, top, left + cw, top + ch))
        if k == "rotate":  # expand=True: 모서리를 자르지 않고 캔버스를 키움. 빈 곳은 Padding과 같은 흰색
            return F.rotate(img, p, interpolation=InterpolationMode.BILINEAR, expand=True, fill=list(WHITE))
        if k == "grayscale":
            return F.to_grayscale(img, num_output_channels=3)
        if k == "slic":  # 슈퍼픽셀마다 평균색으로 칠함 → 무늬·질감 제거, 윤곽·색 유지
            from skimage.color import label2rgb
            from skimage.segmentation import slic

            arr = np.asarray(img)
            seg = slic(arr, n_segments=p, compactness=SLIC_COMPACTNESS, start_label=0)
            out = label2rgb(seg, arr, kind="avg", bg_label=-1)
            return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        raise ValueError(k)

    def __repr__(self):
        return f"Variant({self.name}: {self.kind}={self.param})"


class Compose2:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __call__(self, img):
        return self.b(self.a(img))


def val_df() -> pd.DataFrame:
    df = load_metadata()  # train/val만
    return df[df["split"] == "val"].reset_index(drop=True)


def make_grid(out_path: Path, seed: int = 0):
    """클래스별 Val 1장 × 모든 변형. 사진이 들어가므로 outputs/samples/(Git 제외)에 저장합니다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.transforms import ResizePad

    df = val_df()
    rows = df.groupby("target_id").sample(1, random_state=seed).sort_values("target_id")
    names = list(VARIANTS)
    fig, axes = plt.subplots(len(rows), len(names), figsize=(1.6 * len(names), 1.9 * len(rows)))
    rp = ResizePad()
    for i, (_, r) in enumerate(rows.iterrows()):
        with Image.open(ROOT / "fashion_dataset" / r["image_path"]) as im:
            img = im.convert("RGB")
        for j, n in enumerate(names):
            ax = axes[i, j]
            ax.imshow(rp(Variant(n)(img)))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(n, fontsize=8)
            if j == 0:
                ax.set_ylabel(CLASS_NAMES[r["target_id"]], fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"grid: {out_path} (image_id: {', '.join(rows['image_id'])})")


def load_run(run_dir: Path, device):
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if cfg.get("resize", "pad") != "pad":
        raise ValueError(f"{run_dir.name}: resize={cfg.get('resize')} — 이 스크립트는 Padding 전처리 run만 다룹니다")
    model = build_model(cfg["mode"], train_scope=cfg.get("train_scope"))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["epoch"]


def per_class_f1(y, p):
    return f1_score(y, p, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true", help="확인 그리드만 저장")
    ap.add_argument("--runs", nargs="+", help="best.pt가 있는 run 폴더")
    ap.add_argument("--out", help="결과 폴더 (outputs/analysis/...)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), help="일부만 돌릴 때")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="코드 점검용: Val 앞 N장만")
    args = ap.parse_args()

    if args.grid:
        make_grid(ROOT / "outputs" / "samples" / "robustness_check" / "grid_variants.jpg")
        return
    if not args.runs or not args.out:
        ap.error("--runs와 --out이 필요합니다 (또는 --grid)")
    if "none" not in args.variants:
        args.variants = ["none"] + args.variants

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dirs = [Path(r) for r in args.runs]
    models = {}
    for rd in run_dirs:
        models[rd.name] = load_run(rd, device)
        print(f"loaded {rd.name} (best epoch {models[rd.name][1]})")

    df = val_df()
    if args.limit:
        df = df.iloc[: args.limit]
    base_tf = build_transform(False)
    recs, t0 = [], time.perf_counter()
    for vname in args.variants:
        ds = FashionDataset(df, Compose2(Variant(vname), base_tf))
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True)
        probs = {k: [] for k in models}
        tv = time.perf_counter()
        with torch.inference_mode():
            for x, _ in dl:
                x = x.to(device, non_blocking=True)
                for k, (m, _) in models.items():
                    probs[k].append(torch.softmax(m(x), 1).cpu().numpy())
        for k in models:
            P = np.concatenate(probs[k])
            recs.append(pd.DataFrame({
                "run": k, "variant": vname, "image_id": ds.image_ids, "label": ds.labels,
                "pred": P.argmax(1), "top1_prob": P.max(1), "p_true": P[np.arange(len(P)), ds.labels],
            }))
        print(f"{vname:12s} {time.perf_counter() - tv:6.1f}s")
    pred = pd.concat(recs, ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions.csv.gz", index=False, float_format="%.6g")

    # 스크립트 검증: none 예측이 학습 때 저장한 val_predictions.csv와 같은지
    checks = []
    for rd in run_dirs:
        vp = pd.read_csv(rd / "val_predictions.csv")[["image_id", "pred", "top1_prob"]]
        mine = pred[(pred.run == rd.name) & (pred.variant == "none")].merge(vp, on="image_id", suffixes=("", "_saved"))
        checks.append({"run": rd.name, "n": len(mine), "pred_match": float((mine.pred == mine.pred_saved).mean()),
                       "top1_prob_max_abs_diff": float((mine.top1_prob - mine.top1_prob_saved).abs().max())})
    pd.DataFrame(checks).to_csv(out / "check.csv", index=False)

    rows, pair_rows = [], []
    for k in models:
        base = pred[(pred.run == k) & (pred.variant == "none")].set_index("image_id")
        f1_0, cls_0 = None, None
        for vname in args.variants:
            cur = pred[(pred.run == k) & (pred.variant == vname)].set_index("image_id").loc[base.index]
            y, p = cur.label.values, cur.pred.values
            f1 = f1_score(y, p, average="macro", labels=list(range(5)), zero_division=0)
            cls = per_class_f1(y, p)
            if vname == "none":
                f1_0, cls_0 = f1, cls
            changed = p != base.pred.values
            row = {"run": k, "variant": vname, "macro_f1": f1, "d_macro_f1": f1 - f1_0,
                   "acc": accuracy_score(y, p), "changed_rate": changed.mean(), "n_changed": int(changed.sum()),
                   "n_wrong": int((p != y).sum()),
                   "n_right_to_wrong": int(((base.pred.values == y) & (p != y)).sum()),
                   "n_wrong_to_right": int(((base.pred.values != y) & (p == y)).sum())}
            for i, c in enumerate(CLASS_NAMES):
                row[f"f1_{c}"] = cls[i]
                row[f"d_f1_{c}"] = cls[i] - cls_0[i]
            rows.append(row)
            cnt = pd.crosstab(y, p).reindex(index=range(5), columns=range(5), fill_value=0)
            for t in range(5):
                for q in range(5):
                    if t != q:
                        pair_rows.append({"run": k, "variant": vname, "true": CLASS_NAMES[t],
                                          "pred": CLASS_NAMES[q], "n": int(cnt.loc[t, q])})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    pairs = pd.DataFrame(pair_rows)
    base_n = pairs[pairs.variant == "none"].set_index(["run", "true", "pred"]).n
    pairs["d_n"] = pairs.n.values - base_n.loc[list(zip(pairs.run, pairs.true, pairs.pred))].values
    pairs.to_csv(out / "pairs.csv", index=False)

    env = {"gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "python": platform.python_version(), "torch": torch.__version__,
           "skimage": __import__("skimage").__version__,
           "variants": {v: VARIANTS[v] for v in args.variants}, "slic_compactness": SLIC_COMPACTNESS,
           "runs": {k: {"best_epoch": e} for k, (_, e) in models.items()},
           "n_val": len(df), "total_sec": time.perf_counter() - t0}
    (out / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

    print(pd.DataFrame(checks).to_string(index=False))
    show = summ.groupby("variant", sort=False)[["macro_f1", "d_macro_f1", "changed_rate"]].agg(["mean", "std"])
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
