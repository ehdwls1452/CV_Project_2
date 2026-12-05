"""STEP 4: 학습·평가 루프.

- 지표: Macro F1(핵심), Accuracy, 클래스별 P/R/F1, Confusion Matrix (sklearn.metrics, 3장 노트 기준)
- 시간: GPU 비동기 실행 때문에 cuda.synchronize() 후 잽니다.
"""
import time

import numpy as np
import torch
from src.model import set_frozen_bn_eval
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(model, loader, criterion, optimizer, device, max_batches: int | None = None) -> dict:
    model.train()
    set_frozen_bn_eval(model)  # Transfer FE/Partial: 고정한 층의 BN 통계 유지 (scratch·full은 해당 층 없음)
    _sync(device)
    t0 = time.perf_counter()
    loss_sum, correct, n = 0.0, 0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    _sync(device)
    return {"loss": loss_sum / n, "acc": correct / n, "sec": time.perf_counter() - t0}


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches: int | None = None) -> dict:
    """shuffle=False 로더를 넣으면 preds 순서가 Dataset.image_ids와 같습니다."""
    model.eval()
    _sync(device)
    t0 = time.perf_counter()
    loss_sum, n = 0.0, 0
    labels, preds, probs = [], [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        n += y.size(0)
        labels.append(y.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
        probs.append(torch.softmax(logits, 1).cpu().numpy())
    _sync(device)
    labels, preds = np.concatenate(labels), np.concatenate(preds)
    return {
        "loss": loss_sum / n,
        "acc": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", labels=list(range(5)), zero_division=0),
        "sec": time.perf_counter() - t0,
        "labels": labels,
        "preds": preds,
        "probs": np.concatenate(probs),
    }


def detailed_metrics(labels, preds, class_names) -> dict:
    """클래스별 P/R/F1과 Confusion Matrix (행: 정답, 열: 예측)."""
    idx = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(labels, preds, labels=idx, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", labels=idx, zero_division=0)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=idx).tolist(),
    }
