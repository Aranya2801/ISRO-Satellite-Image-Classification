"""Loading EuroSAT into memory + the train/val/test split.

EuroSAT RGB is small (27k images of 64x64), so the whole thing fits in RAM
as a uint8 array (~330 MB). Decoding 21k jpgs every epoch is wasted CPU time,
so prepare_eurosat.py decodes everything once into an .npz cache and the
training code only ever touches that.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# Folder names as they appear in the official 2750/ directory.
CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# Per-channel stats of the training split (seed 0), in [0,1] units.
# Used by predict.py so inference doesn't need the dataset on disk.
RGB_MEAN = (0.3440, 0.3799, 0.4077)
RGB_STD = (0.2028, 0.1369, 0.1155)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def find_images(root: str | Path) -> list[tuple[Path, int]]:
    """Walk root/** and return (path, label) for every image whose parent dir is a class name.

    Works for the official layout (2750/<Class>/x.jpg) and for mirrors that
    already split into train/ and test/ folders - we ignore those splits and
    make our own, so results are comparable across sources.
    """
    root = Path(root)
    items = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMG_EXTS and p.parent.name in CLASSES:
            items.append((p, CLASSES.index(p.parent.name)))
    if not items:
        raise FileNotFoundError(f"no EuroSAT images found under {root}")
    return items


def stratified_split(labels: np.ndarray, val_frac=0.1, test_frac=0.1, seed=0):
    """Per-class shuffle then cut, so every split has the same class proportions."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_frac))
        n_val = int(round(len(idx) * val_frac))
        test.extend(idx[:n_test])
        val.extend(idx[n_test:n_test + n_val])
        train.extend(idx[n_test + n_val:])
    return {k: np.sort(np.array(v)) for k, v in
            (("train", train), ("val", val), ("test", test))}


def subsample(indices: np.ndarray, labels: np.ndarray, frac: float, seed=0):
    """Class-balanced subset of the training indices (for the label-efficiency runs)."""
    if frac >= 1.0:
        return indices
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels[indices]):
        idx = indices[labels[indices] == c]
        k = max(1, int(round(len(idx) * frac)))
        keep.extend(rng.choice(idx, size=k, replace=False))
    return np.sort(np.array(keep))


class EuroSATCache:
    """Thin wrapper around the npz produced by scripts/prepare_eurosat.py."""

    def __init__(self, cache_path: str | Path, split_path: str | Path | None = None):
        cache_path = Path(cache_path)
        d = np.load(cache_path)
        self.images = d["images"]        # (N, H, W, C) uint8
        self.labels = d["labels"].astype(np.int64)
        # RGB jpgs are uint8 (0..255); multispectral tifs are stored as uint16
        # Sentinel-2 L1C digital numbers (reflectance x 10000)
        self.scale = 255.0 if self.images.dtype == np.uint8 else 10000.0
        split_path = Path(split_path) if split_path else cache_path.with_name("splits.json")
        with open(split_path) as f:
            self.splits = {k: np.array(v) for k, v in json.load(f).items()}

    def tensors(self, split: str, frac: float = 1.0, seed: int = 0):
        idx = self.splits[split]
        if split == "train":
            idx = subsample(idx, self.labels, frac, seed)
        x = torch.from_numpy(self.images[idx].astype(np.int32) if self.images.dtype == np.uint16
                             else self.images[idx]).permute(0, 3, 1, 2).contiguous()
        y = torch.from_numpy(self.labels[idx])
        return x, y

    def channel_stats(self):
        """Mean/std per channel, computed on the training split only."""
        # Accumulate in float64, chunk by chunk. A single float32 reduction over
        # ~90M values drifts badly (gave 0.19 for every channel, true is
        # ~0.34-0.41), and a full float64 copy of the train set is ~2 GB.
        idx = self.splits["train"]
        c = self.images.shape[-1]
        s1, s2, n = np.zeros(c), np.zeros(c), 0
        for i in range(0, len(idx), 2048):
            x = self.images[idx[i:i + 2048]].reshape(-1, c).astype(np.float64) / self.scale
            s1 += x.sum(0)
            s2 += (x ** 2).sum(0)
            n += len(x)
        mean = s1 / n
        std = np.sqrt(s2 / n - mean ** 2)
        return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# augmentation
# ---------------------------------------------------------------------------
# Overhead imagery has no "up". A field rotated 90 degrees is still a field,
# so the natural augmentation group is D4 (4 rotations x optional flip = 8
# transforms). Done on whole batches with torch.rot90/flip, which is basically
# free compared to per-sample PIL transforms.

def d4_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply the k-th element (0..7) of the dihedral group D4 to a NCHW batch."""
    if k >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k % 4, dims=[2, 3])


def random_d4(x: torch.Tensor) -> torch.Tensor:
    """Independent random D4 element per sample."""
    out = torch.empty_like(x)
    ks = torch.randint(0, 8, (x.shape[0],))
    for k in range(8):
        m = ks == k
        if m.any():
            out[m] = d4_transform(x[m], k)
    return out


def random_crop_reflect(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Reflect-pad then random crop back to the original size, one offset per sample."""
    n, c, h, w = x.shape
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    oy = torch.randint(0, 2 * pad + 1, (n, 1))
    ox = torch.randint(0, 2 * pad + 1, (n, 1))
    iy = (oy + torch.arange(h))[:, :, None]          # n,h,1
    ix = (ox + torch.arange(w))[:, None, :]          # n,1,w
    out = xp.permute(0, 2, 3, 1)[torch.arange(n)[:, None, None], iy, ix]   # n,h,w,c
    return out.permute(0, 3, 1, 2).contiguous()


def color_jitter(x: torch.Tensor, strength: float = 0.1) -> torch.Tensor:
    """Small per-sample brightness/contrast change. x is float in [0,1]."""
    n = x.shape[0]
    b = 1 + (torch.rand(n, 1, 1, 1) * 2 - 1) * strength
    c = 1 + (torch.rand(n, 1, 1, 1) * 2 - 1) * strength
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * c + mean) * b


class BatchLoader:
    """Minimal in-memory loader. Much faster than DataLoader for tiny images on CPU."""

    def __init__(self, x_u8, y, batch_size=128, shuffle=False, aug="none",
                 mean=None, std=None, seed=0, add_indices=False, scale=None):
        self.x, self.y = x_u8, y
        if scale is None:
            scale = 255.0 if x_u8.dtype == torch.uint8 else 10000.0
        self.scale = scale
        self.add_indices = add_indices
        self.bs, self.shuffle, self.aug = batch_size, shuffle, aug
        c = x_u8.shape[1]
        self.mean = torch.tensor(mean if mean is not None else [0.5] * c).view(1, -1, 1, 1).float()
        self.std = torch.tensor(std if std is not None else [0.25] * c).view(1, -1, 1, 1).float()
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            xb = self.x[idx].float() / self.scale
            if self.aug in ("flip", "d4", "d4+", "robust"):
                if self.aug == "flip":
                    m = torch.rand(len(idx)) < 0.5
                    xb[m] = torch.flip(xb[m], dims=[3])
                else:
                    xb = random_d4(xb)
            if self.aug in ("d4+", "robust"):
                xb = random_crop_reflect(xb, pad=4)
                xb = color_jitter(xb, 0.1)
            if self.aug == "robust":
                from .corruptions import random_train_corruption
                xb = random_train_corruption(xb.clamp(0, 1))
            if self.add_indices and xb.shape[1] == 3:
                from .indices import rgb_index_stack
                ind = rgb_index_stack(xb.clamp(0, 1)) * 2.0   # roughly unit scale
                xb = torch.cat([(xb - self.mean) / self.std, ind], dim=1)
            else:
                xb = (xb - self.mean) / self.std
            yield xb, self.y[idx]
