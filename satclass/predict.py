"""Classify image tiles with a trained checkpoint.

    python -m satclass.predict --ckpt runs/main_resnet-se_d4plus/best.pt img1.jpg img2.png
    python -m satclass.predict --ckpt ... --tta big_scene.png   # 8-way D4 test-time augmentation

Inputs larger than 64x64 are resized, so this is meant for EuroSAT-like tiles
(~640 m x 640 m at 10 m GSD). For a full scene you'd want to tile it first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import CLASSES, RGB_MEAN, RGB_STD, d4_transform
from .models import build_model


def load(ckpt: str | Path):
    ckpt = Path(ckpt)
    cfg_path = ckpt.with_name("config.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"model": "resnet-se"}
    if cfg.get("rgb_indices"):
        raise NotImplementedError("predict.py only supports RGB-only checkpoints")
    model = build_model(cfg["model"], 3, len(CLASSES))
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval()


def preprocess(path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if img.size != (64, 64):
        img = img.resize((64, 64), Image.BILINEAR)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255
    mean = torch.tensor(RGB_MEAN).view(3, 1, 1)
    std = torch.tensor(RGB_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


@torch.no_grad()
def predict(model, x: torch.Tensor, tta=False) -> torch.Tensor:
    if not tta:
        return model(x).softmax(1)
    return torch.stack([model(d4_transform(x, k)).softmax(1) for k in range(8)]).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()

    model = load(args.ckpt)
    for p in args.images:
        probs = predict(model, preprocess(p), args.tta)[0]
        top = probs.topk(args.topk)
        s = ", ".join(f"{CLASSES[i]} {v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"{p}: {s}")


if __name__ == "__main__":
    main()
