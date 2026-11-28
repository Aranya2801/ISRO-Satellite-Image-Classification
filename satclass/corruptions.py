"""Image corruptions for the robustness test.

Picked to roughly mimic things that go wrong with real optical satellite
data, not a generic ImageNet-C list:
  - gaussian_noise : sensor noise
  - blur           : defocus / lower effective resolution (bigger GSD)
  - haze           : thin cloud / atmospheric scattering, blend toward a bright grey
  - brightness     : different sun angle / radiometric calibration
  - jpeg           : lossy downlink / storage compression
  - downsample     : the same scene at ~2x coarser resolution, upsampled back

All functions take a float tensor in [0,1], NCHW, and a severity in 1..5.
"""
from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gaussian_noise(x, s, fixed_seed=True):
    sigma = [0.02, 0.04, 0.06, 0.09, 0.12][s - 1]
    # fixed seed for evaluation so every model sees the exact same noise
    g = torch.Generator().manual_seed(1234 + s) if fixed_seed else None
    return (x + torch.randn(x.shape, generator=g) * sigma).clamp(0, 1)


def _gauss_kernel(sigma):
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def blur(x, s):
    sigma = [0.5, 0.8, 1.1, 1.5, 2.0][s - 1]
    k = _gauss_kernel(sigma)
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    p = len(k) // 2
    x = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, p, p), mode="reflect"), ky, groups=c)
    return x


def haze(x, s):
    a = [0.1, 0.2, 0.3, 0.4, 0.5][s - 1]
    airlight = 0.8
    return x * (1 - a) + airlight * a


def brightness(x, s):
    d = [0.05, 0.1, 0.15, 0.2, 0.3][s - 1]
    return (x + d).clamp(0, 1)


def jpeg(x, s):
    q = [60, 40, 25, 15, 8][s - 1]
    out = torch.empty_like(x)
    arr = (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    for i, a in enumerate(arr):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out[i] = torch.from_numpy(np.array(Image.open(buf))).permute(2, 0, 1).float() / 255
    return out


def downsample(x, s):
    f = [0.8, 0.65, 0.5, 0.4, 0.3][s - 1]
    h = x.shape[-1]
    small = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(small, size=(h, h), mode="bilinear", align_corners=False)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "blur": blur,
    "haze": haze,
    "brightness": brightness,
    "jpeg": jpeg,
    "downsample": downsample,
}


# Subset used as *training* augmentation in the "robust" runs. haze, jpeg and
# downsample are deliberately left out so they act as unseen corruptions.
TRAIN_CORRUPTIONS = ("gaussian_noise", "blur", "brightness")


def random_train_corruption(x, p=0.5, max_severity=3):
    """Corrupt a random half of the batch with one of TRAIN_CORRUPTIONS at severity 1..max."""
    x = x.clone()
    m = torch.rand(x.shape[0]) < p
    if not m.any():
        return x
    idx = m.nonzero().flatten()
    which = torch.randint(0, len(TRAIN_CORRUPTIONS), (len(idx),))
    sev = torch.randint(1, max_severity + 1, (len(idx),))
    for ci, name in enumerate(TRAIN_CORRUPTIONS):
        for s in range(1, max_severity + 1):
            sel = idx[(which == ci) & (sev == s)]
            if len(sel):
                if name == "gaussian_noise":
                    x[sel] = gaussian_noise(x[sel], s, fixed_seed=False)
                else:
                    x[sel] = CORRUPTIONS[name](x[sel], s).clamp(0, 1)
    return x
