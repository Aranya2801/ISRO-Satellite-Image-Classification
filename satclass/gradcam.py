"""Grad-CAM (Selvaraju et al. 2017) for SatResNet.

Written by hand rather than pulling in pytorch-grad-cam - the model exposes
its last feature map through .features(), so it's ~20 lines.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
    """Returns (N, H, W) heatmaps in [0,1], upsampled to the input size."""
    model.eval()
    feats = model.features(x)              # N,C,h,w
    feats.retain_grad()
    logits = model.fc(F.adaptive_avg_pool2d(feats, 1).flatten(1))
    if target is None:
        target = logits.argmax(1)
    score = logits.gather(1, target.view(-1, 1)).sum()
    model.zero_grad()
    score.backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)          # channel weights
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.flatten(1).min(1)[0].view(-1, 1, 1)
    cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
    return cam.detach()
