"""Synthetic GeoTIFF pairs and a translation-equivariant toy model for the inference tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NORM = {"pre_mean": (0.4, 0.4, 0.4), "pre_std": (0.25, 0.25, 0.25), "post_mean": (0.5,), "post_std": (0.2,)}


class ToyModel(nn.Module):
    """Two 3x3 convolutions without padding (receptive field 5 px) on replicate-padded input; {loc, dmg} heads."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.c1 = nn.Conv2d(4, 8, 3, padding=0)
        self.c2 = nn.Conv2d(8, 4, 3, padding=0)
        with torch.no_grad():
            for m in (self.c1, self.c2):
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.3)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.1)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> dict[str, torch.Tensor]:
        x = F.pad(torch.cat([pre, post], dim=1), (2, 2, 2, 2), mode="replicate")
        y = self.c2(torch.tanh(self.c1(x)))
        return {"loc": y[:, :1], "dmg": y[:, 1:]}


def toy_forward(model: nn.Module):
    def fwd(pre: torch.Tensor, post: torch.Tensor):
        o = model(pre.float(), post.float())
        return o["loc"][:, 0], o["dmg"]
    return fwd


def write_pair(directory: Path, height: int, width: int, *, epsg: int = 32633, gsd: float = 1.0, seed: int = 0,
               pre_nodata_box: tuple[int, int, int, int] | None = None) -> tuple[Path, Path]:
    """pre: uint8 RGB with smooth structure (nodata 0 inside ``pre_nodata_box`` = (y0, y1, x0, x1)); post: float32 linear
    amplitude (positive) on the same grid."""
    import rasterio
    from rasterio.transform import from_origin

    rng = np.random.default_rng(seed)
    base = rng.random((3, height // 16 + 2, width // 16 + 2))
    up = np.kron(base, np.ones((16, 16)))[:, :height, :width]
    pre = np.clip(40 + 180 * up + rng.normal(0, 8, (3, height, width)), 1, 255).astype(np.uint8)
    if pre_nodata_box is not None:
        y0, y1, x0, x1 = pre_nodata_box
        pre[:, y0:y1, x0:x1] = 0
    post = (np.exp(rng.normal(0, 0.6, (1, height, width))) * (0.5 + up[:1])).astype(np.float32)
    transform = from_origin(500000.0, 5000000.0, gsd, gsd)
    directory.mkdir(parents=True, exist_ok=True)
    pre_p, post_p = directory / "pre.tif", directory / "post.tif"
    with rasterio.open(pre_p, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=f"EPSG:{epsg}",
                       transform=transform, nodata=0, tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(pre)
    with rasterio.open(post_p, "w", driver="GTiff", width=width, height=height, count=1, dtype="float32", crs=f"EPSG:{epsg}",
                       transform=transform, nodata=-9999.0, tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(post)
    return pre_p, post_p


def reproject_to_4326(src_path: Path, dst_path: Path, *, crop: tuple[float, float] | None = None) -> Path:
    """Copy of a raster in EPSG:4326; ``crop=(fx, fy)`` keeps only the top-left fraction of the extent."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    with rasterio.open(src_path) as src:
        bounds = src.bounds
        if crop is not None:
            fx, fy = crop
            bounds = type(bounds)(bounds.left, bounds.top - (bounds.top - bounds.bottom) * fy,
                                  bounds.left + (bounds.right - bounds.left) * fx, bounds.top)
        transform, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *bounds)
        profile = src.profile.copy()
        profile.update(crs="EPSG:4326", transform=transform, width=w, height=h)
        with rasterio.open(dst_path, "w", **profile) as dst:
            reproject(rasterio.band(src, 1), rasterio.band(dst, 1), src_transform=src.transform, src_crs=src.crs,
                      dst_transform=transform, dst_crs="EPSG:4326", resampling=Resampling.bilinear,
                      src_nodata=src.nodata, dst_nodata=src.nodata)
    return dst_path
