"""STEP 4·5: ResNet18 생성.

- scratch: resnet18(weights=None), 전체 학습
- transfer: ResNet18_Weights.DEFAULT, train_scope로 학습 범위 선택 (2장 1강)
  - fe: backbone 전체 고정, fc만 학습
  - layer4: layer4 + fc 학습 (Partial FT)
  - full: 전체 학습 (Full FT)
  - 순서: 파라미터 고정 → fc 교체 (새 fc는 requires_grad=True)
  - 고정한 층의 BN은 train 중에도 eval로 둡니다(set_frozen_bn_eval). requires_grad=False만으로는
    running_mean/var가 계속 바뀌기 때문입니다.
- 출력층 5클래스, 학습 가능한 파라미터 수 반환
"""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

NUM_CLASSES = 5
TRAIN_SCOPES = {"fe": (), "layer4": ("layer4",), "full": None}


def build_model(mode: str = "scratch", num_classes: int = NUM_CLASSES, train_scope: str | None = None) -> nn.Module:
    if mode == "scratch":
        model = resnet18(weights=None)
    elif mode == "transfer":
        if train_scope not in TRAIN_SCOPES:
            raise ValueError(f"train_scope={train_scope!r}, 가능한 값: {list(TRAIN_SCOPES)}")
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        trainable = TRAIN_SCOPES[train_scope]
        if trainable is not None:  # full이 아니면 지정한 층만 남기고 고정
            for name, p in model.named_parameters():
                p.requires_grad = name.split(".")[0] in trainable
    else:
        raise ValueError(f"mode={mode!r}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # 고정한 뒤 교체 → fc는 학습 대상
    return model


def set_frozen_bn_eval(model: nn.Module) -> int:
    """파라미터가 고정된 BN 층을 eval로 되돌립니다. model.train() 직후에 부릅니다. 바꾼 층 수 반환."""
    n = 0
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and m.weight is not None and not m.weight.requires_grad:
            m.eval()
            n += 1
    return n


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
