# Using this with ISRO (ResourceSat) data

The trained models in this repo are trained on EuroSAT, which is Sentinel-2.
The point of this project was always to end up with something usable on Indian
imagery, so these are my notes on what has to line up before that works and
what I'd expect to break.

## 1. Bands: the RGB model cannot be used on LISS data as-is

ResourceSat-2/2A sensors don't have a blue band.

| Sensor (ResourceSat-2/2A) | Bands | GSD |
|---|---|---|
| LISS-IV (MX) | B2 green, B3 red, B4 NIR | 5.8 m |
| LISS-III | B2 green, B3 red, B4 NIR, B5 SWIR | 23.5 m |
| AWiFS | same four as LISS-III | 56 m |

Closest Sentinel-2 equivalents (centre wavelength):

| LISS band | range (µm) | Sentinel-2 band |
|---|---|---|
| B2 green | 0.52-0.59 | B03 (560 nm) |
| B3 red | 0.62-0.68 | B04 (665 nm) |
| B4 NIR | 0.77-0.86 | B08 (842 nm) |
| B5 SWIR | 1.55-1.70 | B11 (1610 nm) |

So the right way is to train on the multispectral EuroSAT release using only
those bands, which `prepare_eurosat.py` does:

```bash
python scripts/prepare_eurosat.py --src EuroSAT_MS/ --bands liss3 --out data/ --name eurosat_liss3.npz
python -m satclass.train --config configs/base.yaml --data data/eurosat_liss3.npz --name liss3_resnet-se
```

(`--bands liss4` drops SWIR for LISS-IV.) The split file is shared with the
RGB cache, so the test tiles are the same ones.

I haven't run this yet - the MS archive is ~2 GB and I did everything on a
laptop CPU. It's the next thing on the list (see README).

## 2. Ground footprint

A EuroSAT tile is 64 px x 10 m = 640 m. `satclass.scene` keeps that footprint
by cutting `640 / gsd` pixel tiles and resampling each to 64 x 64:

| sensor | tile size |
|---|---|
| LISS-IV, 5.8 m | 110 px (downsampled) |
| Sentinel-2, 10 m | 64 px |
| LISS-III, 23.5 m | 27 px (upsampled) |

Upsampling a 27 px LISS-III tile to 64 px gives a blurry image. The
`downsample` corruption in the robustness test is basically this, and the
accuracy drop there (README, robustness section) is a rough idea of what to
expect. Fine-tuning on resampled tiles would probably be needed.

## 3. Radiometry

EuroSAT-MS stores Sentinel-2 L1C digital numbers, i.e. top-of-atmosphere
reflectance x 10000. LISS products come as DN with per-band gain/offset in the
metadata. Convert to TOA reflectance first (radiance from gain/offset, then
the usual `pi * L * d^2 / (ESUN * cos(sun_zenith))`), multiply by 10000, and
then `--scale 10000` in `satclass.scene` puts it in the same units the model was
trained on. Skipping this step and feeding raw DN is the easiest way to get
garbage predictions.

## 4. Classes

EuroSAT's 10 classes are European land cover. Some map fine onto India
(Forest, River, SeaLake, Highway, Industrial, Residential). Others don't:
"AnnualCrop" vs "PermanentCrop" vs "Pasture" in Europe look very different
from paddy, plantation and fallow land here, and there's no class for
barren/desert, wetland or snow. For real use on Indian scenes the classes should
be remapped to something like the NRSC LULC scheme and the head fine-tuned on
labelled Indian tiles.

## 5. Where to get the data

- **Bhoonidhi** (NRSC's data portal) - ResourceSat LISS-III / LISS-IV / AWiFS
  scenes. A fair amount of it is free after registration.
- **Bhuvan** - for the NRSC LULC maps that can serve as labels.

## Running on a scene

```bash
python -m satclass.scene --ckpt runs/liss3_resnet-se/best.pt \
    --scene R2_LISS3_scene_toa.tif --bands 1,2,3,4 --gsd 23.5 --scale 10000 --out map.png
```

The per-band normalisation stats are read from the run's `config.json`.
