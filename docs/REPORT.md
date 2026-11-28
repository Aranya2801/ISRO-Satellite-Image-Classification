# Small from-scratch CNNs for EuroSAT: what helps, what doesn't, and how brittle they are

*Aranya Ghosh - project write-up, November 2026*

## Abstract

I train compact CNNs (0.5-1.3M parameters) from scratch on EuroSAT RGB under a
fixed CPU budget (12 epochs, 2 cores) and test the common recipe tweaks with
paired significance tests. Squeeze-excitation attention, rotation/flip
augmentation and extra visible-band vegetation-index channels all give
statistically indistinguishable test accuracy (95.6-96.1%, McNemar p > 0.2).
Rotation augmentation doesn't raise accuracy but makes predictions
consistent across rotations (8-view agreement 88.5% → 94.6%), and 8-view
test-time augmentation gives the only significant clean-data gain (96.04 →
96.96%, p = 4e-5). The models are well calibrated (ECE 0.5%) but very fragile:
strong sensor noise drops accuracy to 21%. Training with noise, blur and
brightness augmentation on half of each batch raises mean corrupted accuracy
from 63.3% to 84.7%, and from 63.2% to 80.5% on three corruption types never
seen during training, with no loss in clean accuracy.

## 1. Setup

**Data.** EuroSAT RGB [Helber et al. 2019]: 27,000 Sentinel-2 tiles, 64x64 px at
10 m, 10 classes. Stratified 80/10/10 split with a fixed seed (21,600 / 2,700 /
2,700). The whole dataset is decoded once into a uint8 array, and augmentation
runs on whole batches in torch, so no time goes into JPEG decoding during
training.

**Models.**
- *SimpleCNN*: 5 conv-BN-ReLU layers, 3 max-pools, global average pool. 0.54M params.
- *SatResNet*: pre-activation ResNet with a stride-2 3x3 stem (no 7x7/maxpool,
  which would throw away most of a 64 px tile), 4 stages (32/64/128/256
  channels, one block each), optional squeeze-excitation (r = 8) in every block.
  1.24M / 1.26M params.

**Training.** SGD with Nesterov momentum 0.9, lr 0.1, 1 warm-up epoch then cosine
decay, weight decay 5e-4 (not on BN/bias), batch 128, 12 epochs, no label
smoothing. Checkpoint chosen by validation accuracy. One seed.

**Augmentation.**
- *D4*: one of the 8 elements of the dihedral group (rot90 x flip), per sample.
  Overhead imagery has no canonical orientation, so this is the natural symmetry group.
- *D4+*: D4, reflect-pad-4 random crop, ±10% brightness/contrast.
- *robust*: D4+, then with p = 0.5 one of {Gaussian noise, Gaussian blur,
  brightness shift} at severity 1-3.

**Evaluation.** OA, macro F1, Cohen's κ; exact McNemar test on paired test
predictions [Dietterich 1998]; ECE with 15 bins and temperature scaling fitted
on the validation set [Guo et al. 2017]; corruption robustness in the style of
ImageNet-C [Hendrycks & Dietterich 2019], with six corruptions chosen to match
failure modes of optical EO data:

| corruption | models | severities 1→5 |
|---|---|---|
| Gaussian noise | sensor noise | σ = 0.02 … 0.12 |
| blur | defocus / MTF | σ = 0.5 … 2.0 px |
| haze | thin cloud, scattering | blend 10 … 50% towards 0.8 |
| brightness | sun angle, calibration | +0.05 … +0.30 |
| JPEG | lossy downlink / storage | quality 60 … 8 |
| downsample | coarser GSD | 0.8x … 0.3x then back up |

Haze, JPEG and downsample are never used in training, so they test
generalisation to unseen shifts.

## 2. Results

### 2.1 Clean accuracy and ablations

| run | OA | F1 | vs main (A-only / B-only, p) |
|---|---|---|---|
| main: SatResNet-SE, D4+ | 96.04 | 95.96 | - |
| no SE | 96.11 | 96.06 | 39 / 41, p = 0.91 |
| no augmentation | 96.00 | 95.93 | 52 / 51, p = 1.00 |
| D4 only | 95.93 | 95.82 | 45 / 42, p = 0.83 |
| SimpleCNN | 95.59 | 95.47 | 51 / 39, p = 0.25 |
| + ExG/VARI/GLI channels | 95.63 | 95.58 | 51 / 40, p = 0.29 |
| robust augmentation | 96.33 | 96.29 | 38 / 46, p = 0.45 |
| main + 8-view TTA | **96.96** | **96.91** | 31 / 6, **p = 4e-5** |

"A-only / B-only" = test tiles the main model gets right and the other gets
wrong, and the reverse.

None of the training-side changes is distinguishable from the main model.
Given the binomial standard error of ~0.37 points at n = 2,700, that is not
surprising, but it's worth stating because single-run differences of this size
are often reported as improvements.

The vegetation-index result is a small negative result. ExG, VARI and GLI are
fixed nonlinear functions of RGB, and a conv net can learn something
equivalent in its first layers, so giving them as input adds nothing. Real
indices (NDVI, MNDWI, NDBI) need NIR/SWIR, which is what the multispectral
pipeline (`indices.s2_indices`, `--bands liss3`) is for.

### 2.2 Rotation consistency and TTA

Per-view test accuracy over the 8 D4 transforms of the test set:

| model | min-max per-view OA | all 8 views agree | TTA OA |
|---|---|---|---|
| no augmentation | 94.3 - 96.0 | 88.5% | 96.37 |
| D4 | 95.9 - 96.4 | 94.5% | 96.48 |
| D4+ (main) | 95.9 - 96.5 | 94.6% | 96.96 |
| robust | 95.5 - 96.3 | 94.1% | 96.33 |

The un-augmented model gets its best score on the canonical orientation
(96.0%) and loses up to 1.7 points on rotated copies. It has learned that
"up" in the EuroSAT tiles means something. Training with D4 removes most of
that. TTA helps every model except the robust one, where it changes nothing.
My guess is that the robust model's errors are less dependent on orientation,
but I haven't checked this.

### 2.3 Calibration

| | ECE | NLL | mean confidence |
|---|---|---|---|
| raw | 0.52% | 0.1081 | 96.1% |
| temperature scaled (T = 0.91) | 0.69% | 0.1077 | 96.6% |

The model is slightly under-confident and already well calibrated, so
temperature scaling only nudges NLL. Three likely reasons: the model is small,
training is short (12 epochs, final training accuracy ~96%, so the network
never gets to the memorisation phase), and weight decay is fairly strong.

### 2.4 Robustness

Mean accuracy over severities 1-5 (full curves in
`results/figures/robustness.png`):

| model | noise | blur | bright | haze* | JPEG* | down* | mean | mean unseen |
|---|---|---|---|---|---|---|---|---|
| SimpleCNN D4+ | 38.9 | 53.2 | 74.2 | 65.5 | 63.9 | 47.2 | 57.1 | 58.9 |
| SE, no aug | 46.4 | 71.0 | 64.8 | 60.0 | 71.3 | 67.7 | 63.5 | 66.3 |
| SE, D4+ | 46.8 | 61.9 | 81.4 | 68.7 | 63.8 | 57.0 | 63.3 | 63.2 |
| SE, robust | **85.7** | **89.2** | **92.0** | **78.4** | **74.1** | **88.9** | **84.7** | **80.5** |

Observations:

- Clean accuracy says nothing about robustness. The no-aug and D4+ models
  are both at 96.0% clean, yet each beats the other by 10+ points on some
  corruption. The brightness/contrast jitter in D4+ helps with brightness and
  haze but makes blur and downsampling worse. My best guess for the second
  part is that the crop augmentation pushes the model towards fine texture,
  but I haven't tested that.
- Noise is the worst case for every standard model. A low-capacity
  from-scratch model seems to rely a lot on high-frequency texture.
- Mild re-compression already hurts. EuroSAT tiles are stored as JPEG, and
  re-encoding the test set at quality 95 / 90 / 75 gives 95.7 / 95.7 / 92.1%
  for the main model and 95.7 / 94.8 / 92.0% for the robust one. Anyone
  passing re-saved JPEGs to `predict.py` should know this.
- The robust model improves most on what it trained on (noise +39, blur +27
  points), but the gains carry over to unseen corruptions too: downsampling
  +32 points, which makes sense since it's close to blur; haze +10; JPEG +10.

### 2.5 Label efficiency

| labelled images | epochs | OA |
|---|---|---|
| 216 (1%) | 100 | 70.3 |
| 1,080 (5%) | 50 | 82.4 |
| 5,400 (25%) | 24 | 91.1 |
| 21,600 (100%) | 12 | 96.0 |

Each 5x increase in labels adds 9-12 points at the low end. Caveat: the small runs
also take fewer optimizer steps (200 / 450 / 1032 vs 2028), so this is not a
pure label-count effect.

### 2.6 Errors and explanations

The most frequent confusions are PermanentCrop → HerbaceousVegetation (13),
River → AnnualCrop (9), Residential ↔ Industrial (5 + 5) and River → Highway (4).
All of these are hard to separate at 64 px and 10 m even by eye: thin rivers
look like linear field boundaries or roads, and dense residential blocks look
like industrial roofs. In the Grad-CAM maps (`results/figures/gradcam.png`) the
model mostly attends to the parts of the tile you'd expect.

## 3. Limitations and next steps

Single seed, short training, RGB only, European classes. The pipeline for the
multispectral / LISS-III-band version and for tiling full scenes at arbitrary
GSD is in place and tested on synthetic data. The next step is to train it
on EuroSAT-MS and run it on a ResourceSat LISS-IV scene, see `isro_data.md`.

## References

Helber, Bischke, Dengel, Borth. EuroSAT. IEEE JSTARS 2019.
Hendrycks, Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. ICLR 2019.
Guo, Pleiss, Sun, Weinberger. On calibration of modern neural networks. ICML 2017.
Hu, Shen, Sun. Squeeze-and-excitation networks. CVPR 2018.
Selvaraju et al. Grad-CAM. ICCV 2017.
Dietterich. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 1998.
Woebbecke et al. 1995 (ExG); Gitelson et al. 2002 (VARI).
