"""Model B - MobileNetV3-Large with ImageNet pretrained weights (transfer learning)."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def build_mobilenetv3(num_classes: int = 38, pretrained: bool = True, **kwargs) -> nn.Module:
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    # Replace the ImageNet classifier head with a fresh 38-class head.
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all convolutional feature extractor parameters."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, n_blocks: int = 3) -> int:
    """Unfreeze the last ``n_blocks`` stages of the feature extractor + head."""
    children = list(model.features.children())
    unfrozen = 0
    for block in children[-max(n_blocks, 0):] if n_blocks > 0 else []:
        for p in block.parameters():
            p.requires_grad = True
        unfrozen += 1
    for p in model.classifier.parameters():
        p.requires_grad = True
    return unfrozen


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
