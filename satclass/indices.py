"""Spectral indices.

Two groups:

1. Multispectral indices for Sentinel-2 L1C tiles (EuroSAT-MS, 13 bands).
   NDVI etc. need NIR/SWIR, which the RGB release simply doesn't have.
   These are here for when the MS GeoTIFFs are used (or LISS-III / LISS-IV
   data from Bhuvan, which has G, R, NIR, SWIR - see LISS_BANDS).

2. Visible-band indices that *can* be computed from RGB only (ExG, VARI,
   GLI). These are weaker proxies for vegetation but they let me test whether
   explicitly handing the network an index helps at all.

All functions take float arrays/tensors of reflectance-like values and
return the index with the same spatial shape.
"""
from __future__ import annotations

import torch

EPS = 1e-6

# Sentinel-2 band order in the EuroSAT-MS GeoTIFFs
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07",
            "B08", "B08A", "B09", "B10", "B11", "B12"]
# ResourceSat-2/2A LISS-III / LISS-IV band order (B2 green, B3 red, B4 NIR, B5 SWIR)
LISS_BANDS = ["B2", "B3", "B4", "B5"]


def _nd(a, b):
    return (a - b) / (a + b + EPS)


def ndvi(nir, red):
    return _nd(nir, red)


def ndwi(green, nir):          # McFeeters 1996, open water
    return _nd(green, nir)


def mndwi(green, swir):        # Xu 2006, better at suppressing built-up noise
    return _nd(green, swir)


def ndbi(swir, nir):           # built-up
    return _nd(swir, nir)


def savi(nir, red, L=0.5):
    return (1 + L) * (nir - red) / (nir + red + L + EPS)


def s2_indices(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """x: (..., 13, H, W) Sentinel-2 stack in EuroSAT-MS band order."""
    b = {name: x[..., i, :, :].float() for i, name in enumerate(S2_BANDS)}
    return {
        "ndvi": ndvi(b["B08"], b["B04"]),
        "ndwi": ndwi(b["B03"], b["B08"]),
        "mndwi": mndwi(b["B03"], b["B11"]),
        "ndbi": ndbi(b["B11"], b["B08"]),
        "savi": savi(b["B08"] / 10000, b["B04"] / 10000),
    }


def liss_indices(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """x: (..., 4, H, W) LISS-III/IV stack (G, R, NIR, SWIR). LISS-IV has no SWIR -> pass 3 bands."""
    g, r, n = x[..., 0, :, :].float(), x[..., 1, :, :].float(), x[..., 2, :, :].float()
    out = {"ndvi": ndvi(n, r), "ndwi": ndwi(g, n)}
    if x.shape[-3] >= 4:
        s = x[..., 3, :, :].float()
        out["mndwi"] = mndwi(g, s)
        out["ndbi"] = ndbi(s, n)
    return out


# --- RGB-only -----------------------------------------------------------------

def exg(rgb):
    """Excess green, 2g - r - b on chromatic coordinates (Woebbecke et al. 1995)."""
    s = rgb.sum(dim=-3, keepdim=True) + EPS
    r, g, b = (rgb / s).unbind(dim=-3)
    return 2 * g - r - b


def vari(rgb):
    """Visible Atmospherically Resistant Index (Gitelson et al. 2002)."""
    r, g, b = rgb.unbind(dim=-3)
    return ((g - r) / (g + r - b + EPS)).clamp(-1, 1)


def gli(rgb):
    """Green Leaf Index."""
    r, g, b = rgb.unbind(dim=-3)
    return (2 * g - r - b) / (2 * g + r + b + EPS)


def rgb_index_stack(rgb: torch.Tensor) -> torch.Tensor:
    """(N,3,H,W) in [0,1] -> (N,3,H,W) of [ExG, VARI, GLI]."""
    return torch.stack([exg(rgb), vari(rgb), gli(rgb)], dim=1)
