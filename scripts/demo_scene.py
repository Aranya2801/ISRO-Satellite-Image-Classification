"""Make a fake 'scene' by stitching held-out test tiles into a grid, run
satclass.scene over it, and plot ground truth vs prediction.

Not a real scene (neighbouring tiles come from different countries), but it
exercises the full tiling path end to end and gives a quick visual check.

    python scripts/demo_scene.py --ckpt runs/main_resnet-se_d4plus/best.pt
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from satclass.data import CLASSES, RGB_MEAN, RGB_STD, EuroSATCache  # noqa: E402
from satclass.models import build_model  # noqa: E402
from satclass.scene import PALETTE, classify_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main_resnet-se_d4plus/best.pt")
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--out", default="results/figures/scene_demo.png")
    args = ap.parse_args()

    ds = EuroSATCache("data/eurosat_rgb.npz")
    rng = np.random.default_rng(1)
    g = args.grid
    # blocky layout so it looks a bit like a map: 3x3 tile patches of one class
    layout = rng.integers(0, 10, (g // 3, g // 3)).repeat(3, 0).repeat(3, 1)
    test = ds.splits["test"]
    scene = np.zeros((g * 64, g * 64, 3), dtype=np.uint8)
    for i in range(g):
        for j in range(g):
            pool = test[ds.labels[test] == layout[i, j]]
            scene[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64] = ds.images[rng.choice(pool)]

    model = build_model("resnet-se", 3, 10)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    pred, conf = classify_scene(model, scene, 64, RGB_MEAN, RGB_STD, 255.0)
    acc = (pred == layout).mean()
    print(f"tile accuracy on the mosaic: {acc*100:.1f}%")

    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4))
    ax[0].imshow(scene)
    ax[0].set_title("mosaic of test tiles")
    ax[1].imshow(PALETTE[layout])
    ax[1].set_title("ground truth")
    ax[2].imshow(PALETTE[pred])
    wrong = np.argwhere(pred != layout)
    ax[2].scatter(wrong[:, 1], wrong[:, 0], marker="x", c="k", s=25)
    ax[2].set_title(f"prediction: {acc*100:.1f}% of tiles right (x = wrong)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.legend(handles=[Patch(color=PALETTE[k] / 255, label=c) for k, c in enumerate(CLASSES)],
               loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.14, wspace=0.05)
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
