"""Fast tests, no dataset needed. Run with: pytest -q"""
import json

import numpy as np
import pytest
import torch

from satclass import corruptions, indices
from satclass.data import (BatchLoader, EuroSATCache, d4_transform, random_crop_reflect,
                           random_d4, stratified_split, subsample)
from satclass.gradcam import gradcam
from satclass.metrics import ece, fit_temperature, summarize
from satclass.models import build_model


# ---------------------------------------------------------------- data

def test_split_is_disjoint_and_stratified():
    y = np.repeat(np.arange(10), [300, 300, 300, 250, 250, 200, 250, 300, 250, 300])
    s = stratified_split(y, 0.1, 0.1, seed=0)
    allidx = np.concatenate(list(s.values()))
    assert len(allidx) == len(y) == len(np.unique(allidx))
    for c in range(10):
        frac = (y[s["test"]] == c).mean()
        assert abs(frac - (y == c).mean()) < 0.01


def test_split_is_deterministic():
    y = np.repeat(np.arange(3), 50)
    a, b = stratified_split(y, seed=7), stratified_split(y, seed=7)
    assert all((a[k] == b[k]).all() for k in a)


def test_subsample_keeps_every_class():
    y = np.repeat(np.arange(10), 100)
    idx = subsample(np.arange(len(y)), y, 0.01, seed=0)
    assert len(idx) == 10 and set(y[idx]) == set(range(10))


def test_d4_group_has_8_distinct_elements_and_identity():
    x = torch.arange(16.).view(1, 1, 4, 4)
    outs = [d4_transform(x, k) for k in range(8)]
    assert torch.equal(outs[0], x)
    assert len({tuple(o.flatten().tolist()) for o in outs}) == 8


def test_augmentations_keep_shape():
    x = torch.rand(5, 3, 64, 64)
    assert random_d4(x).shape == x.shape
    assert random_crop_reflect(x).shape == x.shape


def test_cache_and_loader(tmp_path):
    imgs = np.random.randint(0, 255, (40, 64, 64, 3), dtype=np.uint8)
    labels = np.repeat(np.arange(10), 4)
    np.savez(tmp_path / "eurosat_rgb.npz", images=imgs, labels=labels)
    s = stratified_split(labels, 0.25, 0.25)
    (tmp_path / "splits.json").write_text(json.dumps({k: v.tolist() for k, v in s.items()}))
    ds = EuroSATCache(tmp_path / "eurosat_rgb.npz")
    mean, std = ds.channel_stats()
    assert np.allclose(mean, imgs[s["train"]].reshape(-1, 3).mean(0) / 255, atol=1e-4)
    x, y = ds.tensors("train")
    dl = BatchLoader(x, y, 8, shuffle=True, aug="d4+", mean=mean, std=std, add_indices=True)
    xb, yb = next(iter(dl))
    assert xb.shape == (8, 6, 64, 64) and xb.dtype == torch.float32


# ---------------------------------------------------------------- models

@pytest.mark.parametrize("name", ["simplecnn", "resnet", "resnet-se", "resnet-wide"])
@pytest.mark.parametrize("in_ch", [3, 6])
def test_model_forward(name, in_ch):
    m = build_model(name, in_ch=in_ch)
    assert m(torch.randn(2, in_ch, 64, 64)).shape == (2, 10)


def test_gradcam_range():
    m = build_model("resnet-se")
    cam = gradcam(m, torch.randn(3, 3, 64, 64))
    assert cam.shape == (3, 64, 64)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


# ---------------------------------------------------------------- metrics

def test_summarize_perfect_and_kappa():
    y = np.array([0, 1, 2, 2, 1, 0])
    m = summarize(y, y, 3)
    assert m["oa"] == 1 and m["kappa"] == pytest.approx(1) and m["macro_f1"] == pytest.approx(1)
    m = summarize(y, np.zeros_like(y), 3)
    assert m["kappa"] == pytest.approx(0)


def test_ece_zero_when_calibrated():
    # confidence 1.0 and always right -> ECE 0
    p = np.eye(4)[[0, 1, 2, 3]]
    assert ece(p, np.arange(4))[0] == pytest.approx(0)


def test_temperature_recovers_scale():
    torch.manual_seed(0)
    y = torch.randint(0, 5, (4000,))
    true_logits = torch.randn(4000, 5) + 2 * torch.nn.functional.one_hot(y, 5)
    # sample labels from the true model, then make the model overconfident by x3
    y = torch.distributions.Categorical(logits=true_logits).sample()
    T = fit_temperature(true_logits * 3, y)
    assert 2.5 < T < 3.5


# ---------------------------------------------------------------- indices / corruptions

def test_ndvi_values():
    nir, red = torch.tensor([0.5]), torch.tensor([0.1])
    assert indices.ndvi(nir, red).item() == pytest.approx(0.4 / 0.6, rel=1e-4)
    assert indices.ndvi(red, red).item() == pytest.approx(0, abs=1e-5)


def test_s2_indices_shapes():
    x = torch.rand(2, 13, 8, 8) * 3000
    out = indices.s2_indices(x)
    assert set(out) == {"ndvi", "ndwi", "mndwi", "ndbi", "savi"}
    assert all(v.shape == (2, 8, 8) for v in out.values())
    assert all(v.abs().max() <= 1.5 for v in out.values())


def test_rgb_index_stack():
    rgb = torch.rand(4, 3, 16, 16)
    assert indices.rgb_index_stack(rgb).shape == (4, 3, 16, 16)
    green = torch.zeros(1, 3, 2, 2)
    green[:, 1] = 1
    assert indices.exg(green).min() > 1.9


@pytest.mark.parametrize("name", list(corruptions.CORRUPTIONS))
def test_corruptions_bounded_and_monotone(name):
    torch.manual_seed(0)
    x = torch.rand(4, 3, 64, 64)
    fn = corruptions.CORRUPTIONS[name]
    d1 = (fn(x, 1) - x).abs().mean()
    d5 = (fn(x, 5) - x).abs().mean()
    y = fn(x, 5)
    assert y.shape == x.shape and y.min() >= -1e-6 and y.max() <= 1 + 1e-6
    assert d5 > d1


def test_mcnemar():
    from satclass.metrics import mcnemar
    y = np.zeros(100, dtype=int)
    same = np.zeros(100, dtype=int)
    assert mcnemar(y, same, same)[2] == 1.0
    a = np.zeros(100, dtype=int)
    b = np.ones(100, dtype=int)
    b[:70] = 0                       # B wrong on 30 where A is right
    bb, cc, p = mcnemar(y, a, b)
    assert (bb, cc) == (30, 0) and p < 1e-6


def test_train_corruption_changes_about_half():
    from satclass.corruptions import random_train_corruption
    torch.manual_seed(0)
    x = torch.rand(400, 3, 16, 16)
    y = random_train_corruption(x, p=0.5)
    changed = ((y - x).abs().flatten(1).max(1)[0] > 1e-6).float().mean()
    assert 0.35 < changed < 0.65
    assert y.min() >= 0 and y.max() <= 1


def test_prepare_multispectral_tifs(tmp_path):
    """Fake EuroSAT_MS tree -> liss3 band subset -> trains for one step."""
    tifffile = pytest.importorskip("tifffile")
    import subprocess
    import sys
    from pathlib import Path
    from satclass.data import CLASSES
    src = tmp_path / "ms"
    rng = np.random.default_rng(0)
    for c in CLASSES:
        (src / c).mkdir(parents=True)
        for i in range(3):
            tifffile.imwrite(src / c / f"{c}_{i}.tif",
                             rng.integers(0, 4000, (64, 64, 13), dtype=np.uint16))
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/prepare_eurosat.py"), "--src", str(src),
                    "--out", str(tmp_path), "--bands", "liss3", "--name", "ms.npz"],
                   check=True, capture_output=True)
    ds = EuroSATCache(tmp_path / "ms.npz")
    assert ds.images.shape == (30, 64, 64, 4) and ds.images.dtype == np.uint16
    x, y = ds.tensors("train")
    mean, std = ds.channel_stats()
    assert 0.1 < mean.mean() < 0.3           # ~2000/10000
    xb, _ = next(iter(BatchLoader(x, y, 4, aug="d4+", mean=mean, std=std)))
    m = build_model("resnet-se", in_ch=4)
    assert m(xb).shape == (4, 10)


def test_classify_scene_tiling():
    from satclass.scene import classify_scene
    m = build_model("resnet", in_ch=4).eval()
    scene = np.random.randint(0, 3000, (27 * 3 + 5, 27 * 4, 4)).astype(np.uint16)
    pred, conf = classify_scene(m, scene, 27, [0.2] * 4, [0.1] * 4, 10000.0)
    assert pred.shape == (3, 4) and conf.shape == (3, 4)
    assert ((conf > 0) & (conf <= 1)).all()
