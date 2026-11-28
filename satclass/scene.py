"""Run a trained model over a whole scene by tiling it.

    python -m satclass.scene --ckpt runs/<run>/best.pt --scene scene.tif \\
        --gsd 23.5 --bands 1,2,3,4 --scale 10000 --out landcover.png

EuroSAT tiles are 64 px at 10 m, i.e. ~640 m on a side. To keep the same
ground footprint on another sensor the tile size in pixels is
640 / gsd (27 px for LISS-III at 23.5 m, 110 px for LISS-IV at 5.8 m), and
each tile is resampled to 64x64 before it goes into the network.

--bands picks (1-based) bands from the input in the order the model was
trained on. --scale must turn the input into the same units as training
(Sentinel-2 L1C DN / 10000 = TOA reflectance). For ISRO products that means
converting DN to TOA reflectance first using the gain/offset in the product
metadata - this script does not do that for you. See docs/isro_data.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES
from .models import build_model

# one colour per class for the output map
PALETTE = np.array([
    [230, 200, 90], [20, 100, 30], [150, 200, 90], [120, 120, 120], [200, 60, 60],
    [190, 230, 140], [210, 140, 60], [240, 120, 160], [60, 130, 230], [20, 40, 140],
], dtype=np.uint8)


def read_scene(path):
    p = str(path)
    if p.lower().endswith((".tif", ".tiff")):
        import tifffile
        a = tifffile.imread(p)
        if a.ndim == 3 and a.shape[0] < a.shape[-1] and a.shape[0] <= 16:
            a = np.moveaxis(a, 0, -1)
    else:
        from PIL import Image
        a = np.asarray(Image.open(p).convert("RGB"))
    return a if a.ndim == 3 else a[..., None]


@torch.no_grad()
def classify_scene(model, scene, tile_px, mean, std, scale, batch=256):
    """scene: (H, W, C) array. Returns (rows, cols) class ids and max probabilities."""
    h, w, c = scene.shape
    rows, cols = h // tile_px, w // tile_px
    x = torch.from_numpy(scene[:rows * tile_px, :cols * tile_px].astype(np.float32)) / scale
    tiles = x.view(rows, tile_px, cols, tile_px, c).permute(0, 2, 4, 1, 3).reshape(-1, c, tile_px, tile_px)
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    preds, confs = [], []
    for i in range(0, len(tiles), batch):
        t = tiles[i:i + batch]
        if tile_px != 64:
            t = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False,
                              antialias=tile_px > 64)
        p = model((t - mean) / std).softmax(1)
        confs.append(p.max(1).values)
        preds.append(p.argmax(1))
    return torch.cat(preds).view(rows, cols).numpy(), torch.cat(confs).view(rows, cols).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--gsd", type=float, default=10.0, help="metres per pixel of the scene")
    ap.add_argument("--bands", default=None, help="1-based band list, e.g. 1,2,3,4")
    ap.add_argument("--scale", type=float, default=255.0)
    ap.add_argument("--mean", default=None,
                    help="comma list; default: taken from the run's config.json, else RGB EuroSAT stats")
    ap.add_argument("--std", default=None)
    ap.add_argument("--out", default="landcover.png")
    args = ap.parse_args()

    from .data import RGB_MEAN, RGB_STD
    scene = read_scene(args.scene)
    if args.bands:
        scene = scene[..., [int(b) - 1 for b in args.bands.split(",")]]
    c = scene.shape[-1]

    cfg_path = Path(args.ckpt).with_name("config.json")
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"model": "resnet-se"}
    mean = ([float(v) for v in args.mean.split(",")] if args.mean
            else cfg.get("mean", list(RGB_MEAN)))
    std = ([float(v) for v in args.std.split(",")] if args.std
           else cfg.get("std", list(RGB_STD)))
    assert len(mean) == c == len(std), "mean/std must have one value per band"

    model = build_model(cfg["model"], c, len(CLASSES))
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    tile_px = max(8, int(round(640 / args.gsd)))
    pred, conf = classify_scene(model, scene, tile_px, mean, std, args.scale)
    print(f"scene {scene.shape}, tile {tile_px}px -> {pred.shape[0]}x{pred.shape[1]} tiles")
    for k, n in zip(*np.unique(pred, return_counts=True)):
        print(f"  {CLASSES[k]:<22s}{n / pred.size * 100:5.1f}%")

    from PIL import Image
    Image.fromarray(PALETTE[pred]).resize((pred.shape[1] * 8, pred.shape[0] * 8),
                                          Image.NEAREST).save(args.out)
    np.save(Path(args.out).with_suffix(".npy"), pred)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
