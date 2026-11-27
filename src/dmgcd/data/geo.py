"""CRS helpers: metric (UTM) frames per event, footprints in metres.

BRIGHT ships images in mixed CRSs (verified 2026-11-27 on all 4246 masks): UTM zones, EPSG:4326
(degrees: bata, congo, haiti, noto), EPSG:3857 (hawaii) and EPSG:26913 (marshall); one event
(ukraine) spans two UTM zones. Spatial blocks, buffers and overlaps are defined in metres, so every
event gets ONE metric CRS (:func:`event_metric_epsg`) and all footprints of that event are
transformed into it (:func:`bounds_to_metric`). Footprints are axis-aligned bounding boxes of the
densified transformed image boundary, i.e. slightly conservative (never smaller than the image).
"""

from __future__ import annotations

import functools
import math
import statistics
from typing import Iterable, Sequence

from pyproj import CRS, Transformer

__all__ = [
    "WEB_MERCATOR_EPSG",
    "utm_epsg_for_lonlat",
    "is_metric_epsg",
    "event_metric_epsg",
    "transformer",
    "bounds_to_metric",
    "bounds_center_lonlat",
    "tile_bounds",
]

WEB_MERCATOR_EPSG = 3857
Bounds = tuple[float, float, float, float]


def utm_epsg_for_lonlat(lon: float, lat: float) -> int:
    """Return the WGS84 UTM zone EPSG code (326xx north, 327xx south) containing ``(lon, lat)``.

    Raises:
        ValueError: non-finite coordinates or latitude outside [-90, 90].
    """
    if not (math.isfinite(lon) and math.isfinite(lat)) or abs(lat) > 90:
        raise ValueError(f"invalid lon/lat ({lon}, {lat})")
    zone = int((((lon + 180.0) % 360.0) // 6.0) + 1)
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


@functools.lru_cache(maxsize=256)
def is_metric_epsg(epsg: int) -> bool:
    """True when ``epsg`` is a projected CRS in metres with near-true scale (EPSG:3857 is excluded)."""
    if epsg == WEB_MERCATOR_EPSG:
        return False
    crs = CRS.from_epsg(epsg)
    if not crs.is_projected:
        return False
    units = {(ax.unit_name or "").lower() for ax in crs.axis_info}
    return units <= {"metre", "meter"}


def event_metric_epsg(native_epsgs: Iterable[int], centers_lonlat: Sequence[tuple[float, float]]) -> int:
    """Choose the metric CRS of one event.

    Rule: if every image of the event uses the same metric projected CRS (:func:`is_metric_epsg`),
    keep it; otherwise (geographic, Web Mercator or several zones) use the WGS84 UTM zone of the
    median image centre.

    Args:
        native_epsgs: EPSG code of each image.
        centers_lonlat: ``(lon, lat)`` of each image centre (same order, at least one).

    Raises:
        ValueError: no images.
    """
    codes = set(int(e) for e in native_epsgs)
    if not centers_lonlat:
        raise ValueError("event_metric_epsg needs at least one image centre")
    if len(codes) == 1:
        (only,) = codes
        if is_metric_epsg(only):
            return only
    lon = statistics.median(c[0] for c in centers_lonlat)
    lat = statistics.median(c[1] for c in centers_lonlat)
    return utm_epsg_for_lonlat(lon, lat)


@functools.lru_cache(maxsize=256)
def transformer(src_epsg: int, dst_epsg: int) -> Transformer:
    """Cached ``always_xy`` transformer between two EPSG codes."""
    return Transformer.from_crs(CRS.from_epsg(src_epsg), CRS.from_epsg(dst_epsg), always_xy=True)


def bounds_to_metric(bounds: Bounds, src_epsg: int, dst_epsg: int) -> Bounds:
    """Transform ``(minx, miny, maxx, maxy)`` from ``src_epsg`` to ``dst_epsg`` (densified bbox).

    Raises:
        ValueError: the transformed bounds are not finite (point outside the projection domain).
    """
    if src_epsg == dst_epsg:
        return tuple(float(v) for v in bounds)  # type: ignore[return-value]
    out = transformer(src_epsg, dst_epsg).transform_bounds(*bounds, densify_pts=21)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"bounds {bounds} (EPSG:{src_epsg}) not representable in EPSG:{dst_epsg}: {out}")
    return tuple(float(v) for v in out)  # type: ignore[return-value]


def bounds_center_lonlat(bounds: Bounds, epsg: int) -> tuple[float, float]:
    """Return the ``(lon, lat)`` WGS84 coordinates of the centre of ``bounds`` given in ``epsg``."""
    cx = (bounds[0] + bounds[2]) / 2.0
    cy = (bounds[1] + bounds[3]) / 2.0
    if epsg == 4326:
        return float(cx), float(cy)
    lon, lat = transformer(epsg, 4326).transform(cx, cy)
    return float(lon), float(lat)


def tile_bounds(transform6: Sequence[float], row_off: int, col_off: int, height: int, width: int) -> Bounds:
    """Bounds of a pixel window ``[row_off:row_off+height, col_off:col_off+width]`` of a north-up grid.

    Args:
        transform6: affine ``(a, b, c, d, e, f)`` (GDAL order as in rasterio ``Affine``).

    Raises:
        ValueError: rotated/sheared grid (``b`` or ``d`` non-zero).
    """
    a, b, c, d, e, f = (float(v) for v in transform6)
    if b != 0.0 or d != 0.0:
        raise ValueError(f"rotated grids are not supported (transform {tuple(transform6)})")
    x0 = c + col_off * a
    x1 = c + (col_off + width) * a
    y0 = f + row_off * e
    y1 = f + (row_off + height) * e
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
