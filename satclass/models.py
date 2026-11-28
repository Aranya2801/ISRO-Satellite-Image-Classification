"""Models.

Everything here is trained from scratch. I don't use ImageNet weights on
purpose: part of the question I wanted to answer was how far a small,
CPU-trainable network gets on EuroSAT without any pretraining.

  - SimpleCNN     : plain VGG-style baseline, ~0.4M params
  - SatResNet     : small pre-activation ResNet sized for 64x64 tiles,
                    optional squeeze-excitation (SE) channel attention
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SimpleCNN(nn.Module):
    def __init__(self, in_ch=3, num_classes=10, width=32, dropout=0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_bn_relu(in_ch, w), nn.MaxPool2d(2),          # 32
            conv_bn_relu(w, 2 * w), nn.MaxPool2d(2),          # 16
            conv_bn_relu(2 * w, 4 * w), conv_bn_relu(4 * w, 4 * w), nn.MaxPool2d(2),  # 8
            conv_bn_relu(4 * w, 8 * w),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(8 * w, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class SE(nn.Module):
    """Squeeze-and-excitation (Hu et al. 2018)."""

    def __init__(self, ch, r=8):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(ch // r, 4), 1)
        self.fc2 = nn.Conv2d(max(ch // r, 4), ch, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class PreActBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, se=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = SE(cout) if se else nn.Identity()
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        sc = self.short(out) if self.short is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return self.se(out) + sc


class SatResNet(nn.Module):
    """Pre-act ResNet for 64x64 input.

    The stem is a stride-2 3x3 conv (64 -> 32) instead of the usual 7x7 +
    maxpool, which would throw away too much of a tile that is only 64 px wide.
    Four stages at 32/16/8/4 px resolution.
    """

    def __init__(self, in_ch=3, num_classes=10, widths=(32, 64, 128, 256),
                 blocks=(1, 1, 1, 1), se=False, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, widths[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
            nn.Conv2d(widths[0], widths[0], 3, 1, 1, bias=False),
        )
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                stride = 2 if (j == 0 and i > 0) else 1
                layers.append(PreActBlock(cin, w, stride, se=se))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, num_classes)

    def features(self, x):
        """Last conv feature map (used by Grad-CAM)."""
        return F.relu(self.bn(self.layers(self.stem(x))))

    def forward(self, x):
        f = self.features(x)
        return self.fc(self.drop(F.adaptive_avg_pool2d(f, 1).flatten(1)))


def build_model(name: str, in_ch=3, num_classes=10) -> nn.Module:
    name = name.lower()
    if name == "simplecnn":
        return SimpleCNN(in_ch, num_classes)
    if name == "resnet":
        return SatResNet(in_ch, num_classes)
    if name == "resnet-se":
        return SatResNet(in_ch, num_classes, se=True)
    if name == "resnet-wide":
        return SatResNet(in_ch, num_classes, widths=(48, 96, 192, 384), se=True)
    raise ValueError(f"unknown model {name!r}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
