"""Decode EuroSAT once into an .npz cache and write a fixed split.

RGB (jpg) release:
    python scripts/prepare_eurosat.py --src /path/to/EuroSAT_RGB --out data/

Multispectral (13-band GeoTIFF) release, keeping only the bands that
ResourceSat-2/2A LISS-III also has (green, red, NIR, SWIR):
    python scripts/prepare_eurosat.py --src /path/to/EuroSAT_MS --bands liss3 \
        --out data/ --name eurosat_liss3.npz

Get the data from https://github.com/phelber/EuroSAT (EuroSAT_RGB.zip and
EuroSAT_MS.zip, Zenodo record 7711810). Any folder tree with one sub-folder
per class works. The split depends only on the file list + seed, so the RGB
and MS caches end up with the same train/val/test tiles.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from satclass.data import CLASSES, find_images, stratified_split  # noqa: E402
from satclass.indices import S2_BANDS  # noqa: E402

BAND_PRESETS = {
    # ResourceSat LISS-III: B2 green, B3 red, B4 NIR, B5 SWIR  ->  S2 B03, B04, B08, B11
    "liss3": ["B03", "B04", "B08", "B11"],
    # LISS-IV multispectral has no SWIR
    "liss4": ["B03", "B04", "B08"],
    "rgb": ["B04", "B03", "B02"],
    "all": S2_BANDS,
}


def read_tif(path, band_idx):
    import tifffile  # only needed for the MS release
    a = tifffile.imread(path)
    if a.shape[0] == len(S2_BANDS) and a.shape[-1] != len(S2_BANDS):
        a = np.moveaxis(a, 0, -1)          # (C,H,W) -> (H,W,C)
    return a[..., band_idx].astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bands", default=None,
                    help="MS only: preset (liss3, liss4, rgb, all) or comma list like B03,B04,B08")
    ap.add_argument("--name", default="eurosat_rgb.npz")
    args = ap.parse_args()

    items = find_images(args.src)
    print(f"found {len(items)} images")
    if items[0][0].suffix.lower() in (".tif", ".tiff"):
        bands = BAND_PRESETS.get(args.bands or "all") or args.bands.split(",")
        band_idx = [S2_BANDS.index(b) for b in bands]
        print("bands:", bands)
        imgs = np.stack([read_tif(p, band_idx) for p, _ in items])
    else:
        imgs = np.stack([np.asarray(Image.open(p).convert("RGB")) for p, _ in items])
    labels = np.array([y for _, y in items], dtype=np.int16)

    counts = np.bincount(labels, minlength=len(CLASSES))
    for c, n in zip(CLASSES, counts):
        print(f"  {c:<22s}{n:>6d}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / args.name, images=imgs, labels=labels)
    splits = stratified_split(labels, 0.1, 0.1, seed=args.seed)
    with open(out / "splits.json", "w") as f:
        json.dump({k: v.tolist() for k, v in splits.items()}, f)
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
