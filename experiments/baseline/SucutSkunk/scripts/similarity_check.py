"""STEP 3 유사 이미지 점검: ImageNet ResNet18 임베딩 + 코사인 유사도 (train/val만, 4장 1강 1-1).

실행: python -m scripts.similarity_check

1. ResNet18_Weights.DEFAULT, fc=Identity, eval. 입력은 프로젝트 eval transform(비율 유지 + 흰색 Padding)
2. L2 정규화 후 코사인 유사도
   - val → 가장 가까운 train 1장 (분할 간 누수 후보)
   - train → 가장 가까운 다른 product_id의 train 1장 (같은 사진이 다른 상품 ID로 들어간 사례)
   - 기준선: 같은 product_id인 두 사진끼리의 유사도 ("같은 상품이면 보통 이 정도")
3. 유사도 분포와 상위 쌍·구간별 쌍 그리드를 저장하고 눈으로 판정합니다. threshold는 분포와 그리드를 보고 정합니다.
임베딩은 분석 도구로만 씁니다 (모델 입력·라벨로 쓰지 않음).

산출물: outputs/samples/similarity/ (Git 제외)
- summary.txt, pairs_val_train.csv, pairs_train_train.csv, emb_trainval.npz
- grid_val_train_top.jpg, grid_val_train_bands.jpg, grid_train_train_top.jpg
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata
from src.dataset import FashionDataset
from src.transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "samples" / "similarity"
SEED = 42
TOP_K = 24
BAND_RANKS = [50, 100, 200, 400, 800]  # 이 순위부터 4쌍씩: 상위 쌍 아래에서 어디까지 "같은 사진"인지 보기 위함
THRESHOLDS = [0.99, 0.97, 0.95, 0.90, 0.85]

_log: list[str] = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _log.append(line)


@torch.inference_mode()
def embed(df: pd.DataFrame, device) -> np.ndarray:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model.eval().to(device)
    loader = DataLoader(FashionDataset(df, build_transform(train=False)), batch_size=64, shuffle=False, num_workers=0)
    out = []
    for x, _ in loader:
        out.append(model(x.to(device)).float().cpu())
    emb = torch.cat(out)
    return nn.functional.normalize(emb, dim=1).numpy()


def nearest(q: torch.Tensor, ref: torch.Tensor, mask_fn=None):
    """q의 각 행에 대해 ref에서 가장 큰 코사인 유사도와 인덱스. mask_fn(i0, i1)가 True인 칸은 제외."""
    sims, idxs = [], []
    for s in range(0, len(q), 1024):
        S = q[s:s + 1024] @ ref.T
        if mask_fn is not None:
            S[mask_fn(s, s + len(S))] = -2.0
        v, i = S.max(dim=1)
        sims.append(v.cpu()), idxs.append(i.cpu())
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()


def describe(sim: np.ndarray, name: str):
    q = np.quantile(sim, [0.5, 0.9, 0.99, 0.999])
    log(f"    {name}: n={len(sim)}, 중앙값 {q[0]:.3f}, p90 {q[1]:.3f}, p99 {q[2]:.3f}, p99.9 {q[3]:.3f}, 최대 {sim.max():.4f}")
    log("      " + ", ".join(f"≥{t}: {(sim >= t).sum()}" for t in THRESHOLDS))


def pair_grid(pairs: pd.DataFrame, out: Path, title: str, ncol_pairs: int = 4):
    n = len(pairs)
    nrow = int(np.ceil(n / ncol_pairs))
    fig, axes = plt.subplots(nrow, ncol_pairs * 2, figsize=(ncol_pairs * 2 * 1.5, nrow * 2.0))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (_, p) in enumerate(pairs.iterrows()):
        r, c = divmod(k, ncol_pairs)
        for j, side in enumerate(("a", "b")):
            ax = axes[r, c * 2 + j]
            with Image.open(DATA_ROOT / p[f"{side}_path"]) as im:
                ax.imshow(im.convert("RGB"))
            head = f"#{p['rank']} sim {p['sim']:.3f}\n" if j == 0 else "\n"
            ax.set_title(f"{head}{p[f'{side}_split']} {CLASS_NAMES[p[f'{side}_label']]} p{str(p[f'{side}_pid'])[-6:]}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def make_pairs(df_a, df_b, ia, ib, sim) -> pd.DataFrame:
    a, b = df_a.iloc[ia].reset_index(drop=True), df_b.iloc[ib].reset_index(drop=True)
    pairs = pd.DataFrame({
        "sim": sim,
        "a_id": a["image_id"], "a_split": a["split"], "a_label": a["target_id"], "a_pid": a["product_id"], "a_path": a["image_path"],
        "b_id": b["image_id"], "b_split": b["split"], "b_label": b["target_id"], "b_pid": b["product_id"], "b_path": b["image_path"],
    })
    pairs = pairs.sort_values("sim", ascending=False).reset_index(drop=True)
    pairs["rank"] = np.arange(1, len(pairs) + 1)
    return pairs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_metadata()
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)

    t0 = time.time()
    emb_tr, emb_va = embed(tr, device), embed(va, device)
    log(f"[0] 임베딩: ResNet18_Weights.DEFAULT fc=Identity, eval transform, train {emb_tr.shape} val {emb_va.shape}, "
        f"{device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}, {time.time() - t0:.1f}s")
    np.savez_compressed(OUT_DIR / "emb_trainval.npz", train_ids=tr["image_id"].values, val_ids=va["image_id"].values,
                        train=emb_tr, val=emb_va)

    Etr, Eva = torch.from_numpy(emb_tr).to(device), torch.from_numpy(emb_va).to(device)

    # val → train
    s_vt, i_vt = nearest(Eva, Etr)
    p_vt = make_pairs(va, tr, np.arange(len(va)), i_vt, s_vt)
    # train → train (자기 자신과 같은 product_id 제외)
    pid = torch.as_tensor(pd.factorize(tr["product_id"])[0], device=device)
    s_tt, i_tt = nearest(Etr, Etr, mask_fn=lambda s, e: pid[s:e, None] == pid[None, :])
    keep = np.arange(len(tr)) < i_tt  # (a,b)와 (b,a) 중복 제거: 서로 최근접인 경우 한 번만
    mutual = i_tt[i_tt] == np.arange(len(tr))
    sel = keep | ~mutual
    p_tt = make_pairs(tr, tr, np.arange(len(tr))[sel], i_tt[sel], s_tt[sel])

    # 기준선: 같은 product_id인 두 사진끼리의 유사도 (train/val 각각 분할 안에서만 짝이 있음)
    both = pd.concat([tr, va], ignore_index=True)
    E_all = np.concatenate([emb_tr, emb_va])
    s_same = np.array([float(E_all[g[0]] @ E_all[g[1]])
                       for g in both.groupby("product_id").indices.values() if len(g) == 2])

    log("\n[1] 최근접 코사인 유사도 분포")
    describe(s_vt, "val → train")
    describe(s_tt, "train → train (다른 product_id)")
    describe(s_same, "기준선: 같은 product_id의 두 사진")
    p90 = np.quantile(s_same, 0.9)
    log(f"      같은 상품 p90({p90:.3f}) 이상인 다른 ID 최근접: val → train {(s_vt >= p90).sum()}, train → train {(p_tt.sim >= p90).sum()}")

    for name, p in (("val → train", p_vt), ("train → train", p_tt)):
        top = p.head(TOP_K)
        log(f"\n[2] {name} 상위 {TOP_K}쌍: 라벨 일치 {(top.a_label == top.b_label).sum()}/{TOP_K}, 유사도 {top.sim.min():.3f}~{top.sim.max():.3f}")
        for _, r in top.iterrows():
            log(f"    #{r['rank']:>2} {r.sim:.4f}  {r.a_id} ({r.a_split} {CLASS_NAMES[r.a_label]} p{r.a_pid})"
                f"  ↔  {r.b_id} ({r.b_split} {CLASS_NAMES[r.b_label]} p{r.b_pid})")

    p_vt.drop(columns=["a_path", "b_path"]).to_csv(OUT_DIR / "pairs_val_train.csv", index=False, encoding="utf-8-sig")
    p_tt.drop(columns=["a_path", "b_path"]).to_csv(OUT_DIR / "pairs_train_train.csv", index=False, encoding="utf-8-sig")
    pair_grid(p_vt.head(TOP_K), OUT_DIR / "grid_val_train_top.jpg", f"val (left) - nearest train (right), top {TOP_K}")
    bands = pd.concat([p_vt.iloc[r - 1:r + 3] for r in BAND_RANKS])
    pair_grid(bands, OUT_DIR / "grid_val_train_bands.jpg", f"val - train pairs at ranks {BAND_RANKS} (4 each)")
    pair_grid(p_tt.head(TOP_K), OUT_DIR / "grid_train_train_top.jpg", f"train - train (different product_id), top {TOP_K}")
    log("\n[3] 구간별 쌍(val → train):")
    for r in BAND_RANKS:
        log(f"    순위 {r}~{r + 3}: 유사도 {p_vt.sim.iloc[r - 1]:.3f}~{p_vt.sim.iloc[r + 2]:.3f}")
    log(f"\n[4] 산출물 → {OUT_DIR.relative_to(ROOT)}")
    (OUT_DIR / "summary.txt").write_text("\n".join(_log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
