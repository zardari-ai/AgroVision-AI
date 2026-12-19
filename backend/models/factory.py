"""Model registry, builders and Grad-CAM target-layer resolution."""
from __future__ import annotations

import torch.nn as nn

from backend.models.custom_cnn import CustomCNN, build_custom_cnn
from backend.models.efficientnet import build_efficientnet_b0
from backend.models.mobilenet import build_mobilenetv3

MODEL_REGISTRY: dict[str, dict] = {
    "custom_cnn": {
        "display_name": "Custom CNN",
        "builder": build_custom_cnn,
        "transfer_learning": False,
        "summary": "5-block convolutional network (Conv-BN-ReLU-MaxPool x5, GAP, 2 FC layers) trained from scratch.",
        "architecture": CustomCNN.ARCHITECTURE,
    },
    "mobilenetv3": {
        "display_name": "MobileNetV3-Large",
        "builder": build_mobilenetv3,
        "transfer_learning": True,
        "summary": "ImageNet-pretrained MobileNetV3-Large; frozen backbone + new head, then last 3 feature stages fine-tuned.",
        "architecture": [
            "ImageNet-pretrained MobileNetV3-Large backbone (depthwise separable convolutions, SE blocks, h-swish)",
            "New classifier head: Linear(1280 -> 38)",
            "Phase 1: backbone frozen, train head only (AdamW)",
            "Phase 2: unfreeze last 3 feature stages + head, fine-tune with lower learning rate",
            "Early stopping on validation macro F1",
        ],
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "builder": build_efficientnet_b0,
        "transfer_learning": True,
        "summary": "ImageNet-pretrained EfficientNet-B0 with a replaced 38-class head, fine-tuned end-to-end with discriminative learning rates.",
        "architecture": [
            "ImageNet-pretrained EfficientNet-B0 backbone (compound-scaled MBConv blocks, SE attention)",
            "New classifier head: Dropout + Linear(1280 -> 38)",
            "End-to-end fine-tuning: low LR on backbone, higher LR on head",
            "Cosine LR schedule + early stopping on validation macro F1",
        ],
    },
}

MODEL_NAMES: list[str] = list(MODEL_REGISTRY.keys())


def build_model(name: str, num_classes: int = 38, pretrained: bool = True, **kwargs) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")
    return MODEL_REGISTRY[name]["builder"](num_classes=num_classes, pretrained=pretrained, **kwargs)


def display_name(name: str) -> str:
    return MODEL_REGISTRY.get(name, {}).get("display_name", name)


def get_gradcam_target_layer(model: nn.Module, name: str):
    """Return the last convolutional feature layer used by Grad-CAM."""
    if name == "custom_cnn":
        return model.block5.act  # ReLU output of the last conv block (14x14x256)
    if name == "mobilenetv3":
        return model.features[-1]  # final 1x1 projection conv (7x7x960)
    if name == "efficientnet_b0":
        return model.features[-1]  # final MBConv stage output (7x7x1280)
    raise ValueError(f"No Grad-CAM target layer registered for '{name}'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
