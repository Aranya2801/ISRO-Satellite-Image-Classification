# ISRO Satellite Image Classification

Land-cover classification of satellite image tiles (EuroSAT / Sentinel-2) with
small CNNs trained **from scratch on a laptop CPU**, plus the groundwork for
running the same models on ISRO ResourceSat (LISS-III / LISS-IV) data.

I didn't want to just get a high accuracy number on EuroSAT. Fine-tuning an
ImageNet ResNet-50 already gets ~98-99% and tells you very little. What I
wanted to find out was:

1. How far does a ~1M-parameter network get with **no pretraining** and a
   CPU-sized compute budget (12 epochs, 2 cores)?
2. Do the usual extras (channel attention, rotation augmentation, spectral
   index channels) actually help, or do they only look like they help? I check
   this with a paired significance test instead of comparing the third decimal.
3. How **brittle** are these models to the things that really go wrong with
   optical satellite data (sensor noise, haze, blur, compression, coarser
   resolution)? Can cheap augmentation fix that, including for corruptions the
   model never saw during training?
4. How many labels do you actually need?

Every number below comes from code in this repo and can be reproduced with
`scripts/run_experiments.sh` + `scripts/analyze.py`.

---

## Results at a glance

EuroSAT RGB, 27,000 tiles, 10 classes, my own stratified 80/10/10 split
(seed 0, 2,700 test tiles). One seed per configuration, 12 epochs.

| Model | Params | Train aug | Test OA | Macro F1 | κ |
|---|---|---|---|---|---|
| SimpleCNN (VGG-style baseline) | 0.54M | D4+ | 95.59 | 95.47 | 0.951 |
| SatResNet | 1.24M | D4+ | 96.11 | 96.06 | 0.957 |
| SatResNet + SE | 1.26M | none | 96.00 | 95.93 | 0.956 |
| SatResNet + SE | 1.26M | D4 | 95.93 | 95.82 | 0.955 |
| SatResNet + SE | 1.26M | D4+ | 96.04 | 95.96 | 0.956 |
| SatResNet + SE, + ExG/VARI/GLI input channels | 1.26M | D4+ | 95.63 | 95.58 | 0.951 |
| **SatResNet + SE, corruption-aware** | 1.26M | robust | **96.33** | **96.29** | **0.959** |
| SatResNet + SE, D4+, **8-view TTA** | 1.26M | D4+ | **96.96** | **96.91** | - |

*D4 = random rotation by 90° multiples + flip. D4+ = D4 + reflect-pad crop +
light brightness/contrast jitter. robust = D4+ plus Gaussian noise / blur /
brightness shift on half of each batch.*

**Robustness** (mean accuracy over 5 severities):

| Model | clean | noise | blur | brightness | haze* | JPEG* | downsample* | mean (unseen*) |
|---|---|---|---|---|---|---|---|---|
| SimpleCNN, D4+ | 95.6 | 38.9 | 53.2 | 74.2 | 65.5 | 63.9 | 47.2 | 58.9 |
| SatResNet-SE, no aug | 96.0 | 46.4 | 71.0 | 64.8 | 60.0 | 71.3 | 67.7 | 66.3 |
| SatResNet-SE, D4+ | 96.0 | 46.8 | 61.9 | 81.4 | 68.7 | 63.8 | 57.0 | 63.2 |
| **SatResNet-SE, robust** | **96.3** | **85.7** | **89.2** | **92.0** | **78.4** | **74.1** | **88.9** | **80.5** |

\* never used as training augmentation.

## What I found

**1. Architecture and augmentation tweaks: no measurable difference.**
All the RGB variants land between 95.6 and 96.3%. The differences look like
results but they aren't. McNemar's test on the paired test-set predictions
gives p = 0.91 for SE vs no SE, p = 1.0 for D4+ vs no augmentation, p = 0.29
for adding the RGB vegetation indices and p = 0.25 for the ResNet vs the plain
CNN. With 2,700 test images, one standard error on accuracy is already
~0.37 points. A lot of "X improves EuroSAT accuracy by 0.3%" claims I came
across would not survive this check.

**2. Rotation augmentation doesn't raise accuracy, but it changes how the
model behaves.** The no-augmentation model scores the same 96.0%. Rotate the
test tiles, though, and its accuracy moves between 94.3 and 96.0 depending on
the angle, and all 8 rotated views agree on the label for only 88.5% of tiles.
With D4 augmentation that goes up to 94.6% and every view scores 95.9-96.5%.
A field doesn't stop being a field when you rotate it, so this is the
behaviour you want even when the headline number doesn't move.

**3. Test-time augmentation is the cheapest real gain.** Averaging the softmax
over the 8 D4 views takes the main model from 96.04 to **96.96%**: 31 tiles
fixed, 6 broken, McNemar p = 4e-5. That's the only change in this table that
is clearly significant on clean data. It costs 8x inference and no training.

**4. Clean accuracy hides how fragile these models are.** At the highest
severity, Gaussian noise (σ = 0.12) takes the standard model from 96% down to
21%. Haze drops it to 44% and 2x-coarser resolution to 36%. Even re-saving the
test tiles as quality-75 JPEG costs 4 points. A model that gets 96% on
EuroSAT can still fail badly on a hazy scene.

**5. Corruption-aware training fixes most of it, including unseen
corruptions, at no cost on clean data.** Training with noise/blur/brightness
on half the batch raises mean corrupted accuracy from 63.3% to 84.7%. On the
three corruptions it **never saw** (haze, JPEG, downsampling) it goes from
63.2% to 80.5%. Clean accuracy doesn't drop (96.33 vs 96.04, p = 0.45). If
I had to keep one model from this repo, this would be it.

**6. The models are already well calibrated.** ECE is 0.52% on the test set.
Temperature scaling fits T = 0.91 (slightly *under*-confident, the opposite
of the usual deep-net story) and doesn't improve ECE. Likely reasons are the
small model, short training and no label smoothing.

**7. Labels.** With 1% of the training labels (216 images) the model reaches
70.3%, with 5% 82.4%, with 25% 91.1%. Most of the remaining errors are
semantically close pairs: PermanentCrop ↔ HerbaceousVegetation (13 tiles),
River → AnnualCrop (9), Residential ↔ Industrial (10).

<p align="center">
  <img src="results/figures/robustness.png" width="100%"><br>
  <em>Accuracy vs corruption severity. Red is the corruption-aware model.</em>
</p>

<table>
<tr>
<td><img src="results/figures/confusion.png" width="100%"></td>
<td><img src="results/figures/label_efficiency.png" width="100%"><br>
<img src="results/figures/reliability.png" width="100%"></td>
</tr>
</table>

<p align="center">
  <img src="results/figures/gradcam.png" width="100%"><br>
  <em>Grad-CAM for two random test tiles per class (rows 2 and 4). Highway and River follow the
  road and the channel. The one mistake here is a bare, rocky HerbaceousVegetation tile
  predicted as Industrial.</em>
</p>

<p align="center">
  <img src="results/figures/scene_demo.png" width="100%"><br>
  <em>Tiling a "scene" (a mosaic of held-out test tiles) through <code>satclass.scene</code>.</em>
</p>

## Setup

```bash
git clone https://github.com/Aranya2801/ISRO-Satellite-Image-Classification.git
cd ISRO-Satellite-Image-Classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt      # torch, numpy, pillow, pyyaml, matplotlib, pytest
pytest -q                                # 31 tests, no dataset needed, ~20 s
```

Get **EuroSAT_RGB.zip** from the [EuroSAT repo](https://github.com/phelber/EuroSAT)
(Zenodo record 7711810) and decode it once:

```bash
python scripts/prepare_eurosat.py --src path/to/EuroSAT_RGB --out data/
# -> data/eurosat_rgb.npz (27000 x 64 x 64 x 3, ~330 MB) and data/splits.json
```

## Usage

Train (everything in `configs/base.yaml` can be overridden from the CLI):

```bash
python -m satclass.train --config configs/base.yaml                      # main model
python -m satclass.train --config configs/base.yaml --aug robust --name robust
python -m satclass.train --config configs/base.yaml --model simplecnn --train_frac 0.05
```

Reproduce everything above (~2 h on 2 CPU cores, much faster on a GPU):

```bash
bash scripts/run_experiments.sh
python scripts/analyze.py        # tables, TTA, calibration, robustness, Grad-CAM -> results/
python scripts/jpeg_check.py     # the JPEG re-saving numbers
python scripts/demo_scene.py
```

Predict with the included checkpoints:

```bash
python -m satclass.predict --ckpt checkpoints/resnet-se_robust/best.pt --tta forest_tile.png river_tile.png
# forest_tile.png: Forest 0.892, Pasture 0.091, AnnualCrop 0.011
# river_tile.png: River 0.997, Highway 0.002, AnnualCrop 0.001
```

Save tiles as **PNG**, not JPEG. EuroSAT tiles are already JPEG-compressed,
and re-saving them at the usual default quality of 75 drops test accuracy from
96.0% to 92.1% for both shipped models (95.7% at quality 90-95). I found this
because a JPEG-saved AnnualCrop tile came back as Highway.

Classify a whole scene by tiling it (see [docs/isro_data.md](docs/isro_data.md) before using it on LISS data):

```bash
python -m satclass.scene --ckpt checkpoints/resnet-se_robust/best.pt --scene scene.png --gsd 10 --out map.png
```

## Repo layout

```
satclass/
  data.py         EuroSAT cache, stratified split, in-memory batch loader, D4 augmentation
  models.py       SimpleCNN, SatResNet (pre-activation ResNet for 64x64, optional SE)
  train.py        training loop (SGD + cosine, best-on-val checkpointing)
  metrics.py      OA / macro-F1 / kappa, ECE, temperature scaling, McNemar test
  corruptions.py  noise, blur, haze, brightness, JPEG, downsample (5 severities each)
  indices.py      NDVI / NDWI / MNDWI / NDBI / SAVI (Sentinel-2, LISS), ExG / VARI / GLI (RGB)
  gradcam.py      Grad-CAM
  predict.py      CLI for single tiles
  scene.py        tile a full scene at the right ground footprint for any GSD
scripts/          prepare_eurosat.py, run_experiments.sh, analyze.py, jpeg_check.py, demo_scene.py
configs/          base.yaml
checkpoints/      main (D4+) and robust models, 5 MB each
results/          summary.json (every number in this README) + figures
docs/             REPORT.md (longer write-up), isro_data.md (applying this to ResourceSat)
tests/            pytest, runs on synthetic data
```

## Using it on ISRO data

ResourceSat-2/2A LISS-III and LISS-IV **have no blue band**, so the RGB models
here can't be applied to LISS imagery directly. The code already handles the
multispectral EuroSAT release with Sentinel-2 bands matched to LISS
(green/red/NIR/SWIR → B03/B04/B08/B11, `--bands liss3`), and the scene tiler
handles the GSD difference (27 px tiles at 23.5 m, 110 px at 5.8 m). Band
mapping, radiometric conversion and the class mismatch are covered in
[docs/isro_data.md](docs/isro_data.md).

## Limitations

- **One seed per configuration.** That's why I lean on paired McNemar tests
  instead of reading too much into small differences. Seed-to-seed variance is
  not measured.
- **12 epochs** because of the CPU budget. Longer training would probably push
  the main model to ~97-98% and could change some of the ablation results
  (augmentation usually matters more in longer runs).
- **RGB only so far.** The multispectral / LISS-band pipeline is implemented
  and tested on synthetic data but hasn't been trained on EuroSAT-MS yet.
- The label-efficiency runs use more epochs on less data but still take fewer
  total optimizer steps than the full run, so they mix "fewer labels" with
  "less training".
- My own split, not the Neumann et al. split used by some papers, so the
  numbers are not directly comparable to published tables.
- EuroSAT is European. See docs/isro_data.md for why the classes don't map
  cleanly onto Indian land cover.

## Next

- [ ] Train on EuroSAT-MS with LISS-III bands and compare with RGB
- [ ] Run the robust model on a real LISS-IV scene from Bhoonidhi (after TOA conversion)
- [ ] 3 seeds for the main ablations
- [ ] Add JPEG re-compression to the robust augmentation (it's the weakest unseen corruption)
- [ ] Remap classes to the NRSC LULC scheme and fine-tune on Indian tiles

## References

- Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS 2019
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017
- Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018
- Selvaraju et al., *Grad-CAM*, ICCV 2017
- Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, Neural Computation 1998 (McNemar)

## License

MIT, see [LICENSE](LICENSE). EuroSAT is distributed by its authors under MIT as well.
