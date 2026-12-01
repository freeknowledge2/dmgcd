"""The ONLY place where raw optical / SAR rasters are normalised to uint8 (tiling and inference share it).

* :func:`normalize_optical` — ``(C,H,W)`` -> ``uint8 (3,H,W)`` RGB;
* :func:`normalize_sar` — ``(1,H,W)`` or ``(H,W)`` -> ``uint8 (1,H,W)``;
* :func:`optical_quality` — contrast / zero-fraction statistics and flags (no exclusion).

uint8 inputs with the expected channel count pass through unchanged (bit-identical); other dtypes are
stretched per channel between the 1st and 99th percentile of VALID pixels (finite, != nodata).

Fixed parameters: both normalisers accept ``params`` returned by an earlier call (e.g. on a deterministic sample
of a whole scene, :mod:`dmgcd.infer`) and then apply exactly that stretch instead of recomputing percentiles —
per-window percentiles would create radiometric seams between inference windows.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

__all__ = ["PERCENTILES", "normalize_optical", "normalize_sar", "optical_quality", "stretch_to_uint8"]

log = logging.getLogger(__name__)

PERCENTILES = (1.0, 99.0)


def stretch_to_uint8(band: np.ndarray, valid: np.ndarray, fixed: dict[str, float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Linearly map ``band`` from its [p1, p99] (over ``valid`` pixels) to [0, 255]; invalid -> 0.

    Args:
        band: 2-D array (any real dtype).
        valid: boolean mask of the same shape.
        fixed: ``{"lo", "hi"}`` of an earlier call to apply instead of this band's percentiles.

    Returns:
        ``(uint8 band, {"lo": p1, "hi": p99, "n_valid": n})``; with no valid pixels the band is all 0.
    """
    out = np.zeros(band.shape, dtype=np.uint8)
    n_valid = int(valid.sum())
    if n_valid == 0 and fixed is None:
        return out, {"lo": 0.0, "hi": 0.0, "n_valid": 0}
    if fixed is not None:
        lo, hi = float(fixed["lo"]), float(fixed["hi"])
    else:
        vals = band[valid].astype(np.float64)
        lo, hi = (float(v) for v in np.percentile(vals, PERCENTILES))
    scale = 255.0 / (hi - lo) if hi > lo else 0.0
    scaled = np.clip((band.astype(np.float64) - lo) * scale, 0.0, 255.0)
    out[valid] = np.round(scaled[valid]).astype(np.uint8)
    return out, {"lo": lo, "hi": hi, "n_valid": n_valid}


def _valid_mask(arr: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else np.ones(arr.shape, dtype=bool)
    if nodata is not None and np.isfinite(nodata):
        valid &= arr != nodata
    return valid


def normalize_optical(arr: np.ndarray, nodata: float | None = None, params: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalise an optical raster to ``uint8 (3,H,W)`` RGB.

    * uint8 with 3 channels -> returned unchanged (same values, bit-identical);
    * more than 3 channels -> first 3 kept, WARNING logged;
    * non-uint8 -> per-channel 1-99 percentile stretch over valid pixels.

    Args:
        arr: ``(C,H,W)`` array.
        nodata: nodata value of the source (excluded from percentiles, mapped to 0).
        params: the ``params`` of an earlier call (same source dtype): its per-channel stretch is applied.

    Returns:
        ``(uint8 array (3,H,W), params)`` where ``params["mode"]`` is ``identity`` or ``stretch``.

    Raises:
        ValueError: not 3-D or fewer than 3 channels.
    """
    if arr.ndim != 3:
        raise ValueError(f"optical raster must be (C,H,W), got shape {arr.shape}")
    c = arr.shape[0]
    if c < 3:
        raise ValueError(f"optical raster needs >= 3 channels, got {c}")
    given = params
    params = {"in_dtype": str(arr.dtype), "in_channels": int(c)}
    if c > 3:
        log.warning("optical raster has %d channels; keeping the first 3 as RGB", c)
        arr = arr[:3]
    if arr.dtype == np.uint8:
        params["mode"] = "identity"
        return np.ascontiguousarray(arr), params
    valid = _valid_mask(arr, nodata).all(axis=0)
    bands = []
    stats = []
    fixed = given.get("channels") if given is not None and given.get("mode") == "stretch" else None
    for ch in range(3):
        b, s = stretch_to_uint8(arr[ch], valid, fixed[ch] if fixed is not None else None)
        bands.append(b)
        stats.append(s)
    params.update(mode="stretch", channels=stats)
    return np.stack(bands, axis=0), params


def normalize_sar(arr: np.ndarray, nodata: float | None = None, params: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalise a single-band SAR raster to ``uint8 (1,H,W)``.

    * uint8 -> unchanged;
    * float / uint16 / other: if the minimum valid value is negative the data is already in dB,
      otherwise it is converted with ``10*log10(clip(x, 1e-6))``; then a 1-99 percentile stretch.

    Args:
        arr: ``(1,H,W)`` or ``(H,W)`` array.
        nodata: nodata value (excluded, mapped to 0).
        params: the ``params`` of an earlier call: its dB decision and stretch are applied.

    Returns:
        ``(uint8 array (1,H,W), params)`` with ``params["mode"]`` in ``identity``, ``db``, ``linear_to_db``.

    Raises:
        ValueError: more than one band or wrong dimensionality.
    """
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"SAR raster must be (1,H,W) or (H,W), got shape {arr.shape}")
    fixed = params
    params = {"in_dtype": str(arr.dtype)}
    if arr.dtype == np.uint8:
        params["mode"] = "identity"
        return np.ascontiguousarray(arr), params
    band = arr[0].astype(np.float64)
    valid = _valid_mask(arr[0], nodata)
    if fixed is not None and fixed.get("mode") in ("db", "linear_to_db"):
        already_db = fixed["mode"] == "db"
    else:
        fixed = None
        already_db = bool(valid.any() and float(band[valid].min()) < 0.0)
    if already_db:
        db = band
        params["mode"] = "db"
    else:
        db = 10.0 * np.log10(np.clip(band, 1e-6, None))
        params["mode"] = "linear_to_db"
    out, s = stretch_to_uint8(db, valid & np.isfinite(db), fixed)
    params.update(s)
    return out[None], params


def optical_quality(arr: np.ndarray, low_contrast_std: float = 12.0, max_zero_fraction: float = 0.5) -> dict[str, Any]:
    """Quality statistics of a normalised optical image ``uint8 (3,H,W)``.

    Returns:
        ``{"std", "zero_fraction", "flag_low_contrast", "flag_zero_frac"}`` where ``zero_fraction`` is the
        share of pixels that are 0 in all channels and ``std`` the standard deviation over all values.
    """
    if arr.ndim != 3:
        raise ValueError(f"optical_quality expects (C,H,W), got shape {arr.shape}")
    std = float(arr.astype(np.float32).std())
    zero_fraction = float((arr == 0).all(axis=0).mean())
    return {
        "std": std,
        "zero_fraction": zero_fraction,
        "flag_low_contrast": bool(std < low_contrast_std),
        "flag_zero_frac": bool(zero_fraction > max_zero_fraction),
    }
