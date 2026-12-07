"""STEP 8 추가 분석 (5): Grad-CAM 주목 영역 (Val만). 강의 밖 기법 — 규칙.md "승인되어 쓰는 것 (STEP 8 추가 분석)".

- 대상 층: model.layer4[-1] 출력 (7×7). 해당 클래스 logit의 기울기를 공간 평균해 채널 가중치로 씀 → ReLU → 224로 bilinear 확대
- 사례 (run의 val_predictions.csv 기준): jacket→top / top→jacket 오답 각 top1 확률 상위 N장, jacket·top 정답 각 무작위 N장(seed 0)
  오답은 예측 클래스와 정답 클래스 CAM을 둘 다 그림
- 보조 수치: CAM 질량 중 Padding 영역 비율, 세로 무게중심(0=위, 1=아래, 옷 영역 기준이 아니라 224 캔버스 기준)

실행: python -m scripts.gradcam --run outputs/runs/<run> [--n 8]
산출물: outputs/analysis/step8_gradcam/cam_stats.csv, summary.txt (수치) / outputs/samples/step8_gradcam/*.jpg (사진, Git 제외)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
from PIL import Image

from scripts.robustness_check import load_run, val_df
from src.data import CLASS_NAMES, DATA_ROOT
from src.transforms import SIZE, ResizePad, build_transform

ROOT = Path(__file__).resolve().parent.parent
J, T = CLASS_NAMES.index("jacket"), CLASS_NAMES.index("top")


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor, classes: list[int]) -> tuple[list[np.ndarray], np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        cams = []
        for k, c in enumerate(classes):
            self.model.zero_grad(set_to_none=True)
            logits[0, c].backward(retain_graph=k < len(classes) - 1)
            w = self.grads.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * self.acts).sum(1, keepdim=True))
            cam = Fnn.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
            cam = cam / cam.max().clamp(min=1e-8)
            cams.append(cam.detach().cpu().numpy())
        return cams, torch.softmax(logits, 1)[0].detach().cpu().numpy()


def pad_mask(img: Image.Image) -> np.ndarray:
    """ResizePad 결과에서 Padding 영역 True (원본을 같은 방식으로 배치해 계산)."""
    w, h = img.size
    s = SIZE / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    m = np.ones((SIZE, SIZE), bool)
    m[top:top + nh, left:left + nw] = False
    return m


def select(pred: pd.DataFrame, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    groups = []
    for name, (t, p) in {"jacket->top": (J, T), "top->jacket": (T, J)}.items():
        g = pred[(pred.label == t) & (pred.pred == p)].sort_values("top1_prob", ascending=False).head(n)
        groups.append(g.assign(group=name))
    for name, c in {"jacket ok": J, "top ok": T}.items():
        g = pred[(pred.label == c) & (pred.pred == c)]
        groups.append(g.iloc[rng.choice(len(g), size=min(n, len(g)), replace=False)].assign(group=name))
    return pd.concat(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "outputs/runs/20261204-141933_transfer_full_laptop"))
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    run = Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ep = load_run(run, device)
    cam = GradCAM(model, model.layer4[-1])
    tf = build_transform(False)
    paths = val_df().set_index("image_id")["image_path"]
    pred = pd.read_csv(run / "val_predictions.csv")
    sel = select(pred, args.n)

    out_a = ROOT / "outputs/analysis/step8_gradcam"
    out_s = ROOT / "outputs/samples/step8_gradcam"
    out_a.mkdir(parents=True, exist_ok=True)
    out_s.mkdir(parents=True, exist_ok=True)
    rows, panels = [], {}
    yy = np.linspace(0, 1, SIZE)[:, None]
    for _, r in sel.iterrows():
        with Image.open(DATA_ROOT / paths[r.image_id]) as im:
            img = im.convert("RGB")
        x = tf(img).unsqueeze(0).to(device).requires_grad_(False)
        cls = [int(r.pred)] if r.pred == r.label else [int(r.pred), int(r.label)]
        cams, prob = cam(x, cls)
        pm = pad_mask(img)
        for c, m in zip(cls, cams):
            rows.append({"group": r.group, "image_id": r.image_id, "true": CLASS_NAMES[r.label],
                         "pred": CLASS_NAMES[r.pred], "cam_class": CLASS_NAMES[c], "is_pred_class": c == r.pred,
                         "top1_prob": r.top1_prob, "prob_check": prob[r.pred],
                         "pad_share_canvas": pm.mean(), "cam_mass_in_pad": float(m[pm].sum() / m.sum()),
                         "cam_center_y": float((m * yy).sum() / m.sum())})
        panels.setdefault(r.group, []).append((ResizePad()(img), cams, cls, r))
    st = pd.DataFrame(rows)
    st.to_csv(out_a / "cam_stats.csv", index=False, float_format="%.4f")

    for g, items in panels.items():
        ncol = max(len(c) for _, c, _, _ in items) + 1
        fig, ax = plt.subplots(len(items), ncol, figsize=(2.2 * ncol, 2.3 * len(items)))
        ax = np.atleast_2d(ax)
        for i, (im, cams, cls, r) in enumerate(items):
            ax[i, 0].imshow(im)
            ax[i, 0].set_title(f"{CLASS_NAMES[r.label]}->{CLASS_NAMES[r.pred]} p={r.top1_prob:.2f}", fontsize=7)
            for j in range(1, ncol):
                ax[i, j].axis("off")
                if j - 1 < len(cams):
                    ax[i, j].imshow(im)
                    ax[i, j].imshow(cams[j - 1], cmap="jet", alpha=0.45)
                    ax[i, j].set_title(f"CAM {CLASS_NAMES[cls[j - 1]]}", fontsize=7)
            ax[i, 0].set_xticks([]), ax[i, 0].set_yticks([])
        fig.suptitle(f"{g} ({run.name}, best ep {ep}, layer4[-1])", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_s / f"gradcam_{g.replace('->', '_to_').replace(' ', '_')}.jpg", dpi=100)
        plt.close(fig)

    summ = (st.groupby(["group", "is_pred_class"])[["cam_mass_in_pad", "pad_share_canvas", "cam_center_y"]]
            .agg(["mean", "std"]).round(3))
    txt = (f"run={run.name} best_epoch={ep} n_per_group={args.n}\n"
           f"prob check max |diff| = {float((st.top1_prob - st.prob_check).abs().max()):.4f}\n\n{summ.to_string()}\n")
    (out_a / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
