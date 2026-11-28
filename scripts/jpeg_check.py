"""How much does re-saving the test tiles as JPEG hurt?

EuroSAT tiles are already JPEGs, so this is double compression - what happens
if someone saves a tile with PIL's default quality and feeds it to predict.py.

    python scripts/jpeg_check.py
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from satclass.data import RGB_MEAN, RGB_STD, EuroSATCache  # noqa: E402
from satclass.predict import load  # noqa: E402

QUALITIES = [None, 95, 90, 75]


def reencode(images, q):
    if q is None:
        return images
    out = []
    for a in images:
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "JPEG", quality=q)
        buf.seek(0)
        out.append(np.array(Image.open(buf)))
    return np.stack(out)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ds = EuroSATCache("data/eurosat_rgb.npz")
    idx = ds.splits["test"]
    y = torch.from_numpy(ds.labels[idx])
    mean = torch.tensor(RGB_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(RGB_STD).view(1, 3, 1, 1)
    res = {}
    for name in ["resnet-se_d4plus", "resnet-se_robust"]:
        model = load(f"checkpoints/{name}/best.pt")
        res[name] = {}
        for q in QUALITIES:
            x = torch.from_numpy(reencode(ds.images[idx], q)).permute(0, 3, 1, 2).float() / 255
            x = (x - mean) / std
            pred = torch.cat([model(x[i:i + 500]) for i in range(0, len(x), 500)]).argmax(1)
            res[name][str(q or "original")] = round((pred == y).float().mean().item() * 100, 2)
        print(name, res[name])
    Path("results").mkdir(exist_ok=True)
    with open("results/jpeg_recompression.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
