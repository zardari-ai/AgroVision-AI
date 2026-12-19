"""Model A - Custom CNN trained from scratch (no pretrained weights)."""
from __future__ import annotations

import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU -> MaxPool. Exposes the ReLU for Grad-CAM."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=False)  # non-inplace so Grad-CAM hooks can capture it safely
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.act(self.bn(self.conv(x)))
        return self.pool(x)


class CustomCNN(nn.Module):
    """Five-stage convolutional network designed for 38-class leaf diagnosis.

    224x224x3 -> 112 -> 56 -> 28 -> 14 -> 7 (channels 32/64/128/256/256)
    -> global average pooling -> Dropout -> FC(128) + ReLU -> Dropout -> FC(num_classes).

    ~1.0M parameters, trainable from scratch on CPU in the quick profile.
    """

    ARCHITECTURE = [
        "Input 224x224x3 (ImageNet normalised)",
        "Block 1: Conv3x3(3->32) + BatchNorm + ReLU + MaxPool2",
        "Block 2: Conv3x3(32->64) + BatchNorm + ReLU + MaxPool2",
        "Block 3: Conv3x3(64->128) + BatchNorm + ReLU + MaxPool2",
        "Block 4: Conv3x3(128->256) + BatchNorm + ReLU + MaxPool2",
        "Block 5: Conv3x3(256->256) + BatchNorm + ReLU + MaxPool2",
        "Global Average Pooling (256-d)",
        "Dropout(0.4) -> Fully connected 256->128 + ReLU",
        "Dropout(0.3) -> Fully connected 128->num_classes",
        "Softmax probabilities at inference",
    ]

    def __init__(self, num_classes: int = 38, dropout: float = 0.4, in_channels: int = 3):
        super().__init__()
        self.block1 = ConvBlock(in_channels, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)
        self.block4 = ConvBlock(128, 256)
        self.block5 = ConvBlock(256, 256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.pool(x)
        return self.classifier(x)


def build_custom_cnn(num_classes: int = 38, pretrained: bool = True, **kwargs) -> nn.Module:
    # ``pretrained`` is accepted for a uniform builder signature; this model is
    # always trained from scratch by design.
    return CustomCNN(num_classes=num_classes, dropout=float(kwargs.get("dropout", 0.4)))
