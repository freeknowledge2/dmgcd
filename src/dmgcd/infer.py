"""Stage 6 inference on a new GeoTIFF pair (optical pre, SAR post) with a packaged model.

``python -m dmgcd.infer --pre pre.tif --post post.tif --artifact <dir> --out <dir> [--tile 512] [--overlap 128]
[--batch 8] [--device cuda:0|cpu] [--tta] [--no-temperature] [--resample-to-gsd M] [--write-probs] [--vectorize]``

1. Artifact: ``model_meta.json``, ``model_fp16.pt``, ``norm_stats.json``, temperature (``model_meta.temperature``;
   ``--no-temperature`` -> 1). CUDA: FP16 autocast + ``inference_mode``; CPU: FP32.
2. Output grid = pre. A post raster with another CRS / transform / shape is read through
   ``WarpedVRT(post, crs=pre.crs, transform=pre.transform, width=pre.width, height=pre.height, bilinear)``.
   Post coverage of the pre grid < 90 % -> WARNING; < 10 % -> DataIntegrityError (3).
3. GSD of pre in metres (geographic CRS -> UTM zone of the scene centre); outside
   ``[0.8·p5, 1.25·p95]`` of the training tiles -> WARNING "poza rozkładem treningowym"; ``--resample-to-gsd M``
   resamples both rasters onto a common grid with ``M`` m pixels (output grid = that grid).
4. Normalisation: :func:`dmgcd.data.preprocess.normalize_optical` / ``normalize_sar`` with percentiles computed
   ONCE on a deterministic sample of windows of the whole scene (per-window percentiles would create radiometric
   seams), then the training statistics (``norm_stats.json``).
5. Windows: stride = tile − overlap, the last window pushed against the edge, a scene smaller than a tile is
   padded (reflect); rasters are read window by window (a scene is never read whole).
6. 2-D Hann weights (``outer(hann, hann)``, each factor clamped at 1e-6 (1e-3 left measurable seams); no taper on sides lying on the scene border); ``np.memmap`` float32 accumulators in ``--out``
   (probability x weight for loc and the 3 damage classes, sum of weights); probability = sum / weights.
7. Class: 0 where ``p_loc < τ``, else ``argmax + 1``; nodata in pre or post -> 255.
8. Outputs: ``damage_class.tif`` (uint8, pre georeferencing, nodata 255, DEFLATE, tiled 512, overviews 2/4/8,
   tag ``dmgcd_track``); ``--write-probs``: ``prob_building.tif``, ``prob_{intact,damaged,destroyed}.tif`` (uint8
   0–255); ``--vectorize``: ``components.geojson`` (8-connected regions of class ≥ 1: class = mode, mean
   building probability, area m², simplified by 0.5 px, EPSG:4326); ``summary.json``. The memmaps are deleted
   after success and kept (paths in the report) after a failure.

Note: TTA flips the SAR image, which is not flip-invariant (look direction, layover, shadow); Stage 5 measured
a lower score with TTA. ``--tta`` is available for experiments only.

Exit codes: 0 OK, 2 environment, 3 data (coverage, rasters), 5 disk, 6 artifact, 1 other.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from dmgcd.data.augmentations import normalization_from_stats
from dmgcd.data.preprocess import normalize_optical, normalize_sar
from dmgcd.disk import require_free_gb
from dmgcd.errors import CliResult, DataIntegrityError, DmgcdError, ResumeError, cli_entry
from dmgcd.inference import TTA_TRANSFORMS, Temperature, apply_tta, probs_from_logits, resolve_device
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging

__all__ = [
    "CLASS_NAMES",
    "window_starts",
    "hann_weights",
    "Artifact",
    "load_artifact",
    "gsd_metres",
    "InferenceConfig",
    "run_inference",
    "main",
]

log = logging.getLogger(__name__)

CLASS_NAMES = ("background", "intact", "damaged", "destroyed")
NODATA = 255
MIN_WEIGHT = 1e-6   # per 1-D taper factor; the spec's 1e-3 left a 0.003 seam error (window-edge pixels of a
                    # zero-padded receptive field still counted 1e-3 / 0.49 against the neighbour's centre)
COVERAGE_WARN, COVERAGE_FAIL = 0.90, 0.10
SAMPLE_GRID = 8          # up to 8 x 8 windows for the global percentiles
SAMPLE_WIN = 512


# ------------------------------------------------------------------------------------------ geometry helpers
def window_starts(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering ``[0, length)``: every ``stride``, the last one pushed to ``length - tile``.

    A length shorter than the tile gives ``[0]`` (the window is padded).
    """
    if tile < 1 or stride < 1:
        raise ValueError(f"tile and stride must be >= 1, got {tile}, {stride}")
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def hann_weights(tile: int, edges: tuple[bool, bool, bool, bool] = (False, False, False, False)) -> np.ndarray:
    """``outer(hann, hann)`` float32 ``(tile, tile)``, each 1-D factor clamped at :data:`MIN_WEIGHT`.

    ``edges = (top, bottom, left, right)``: on a side that lies on the scene border no other window overlaps, so
    the taper is replaced by 1 there (otherwise every window has the clamped minimum weight near the border and
    the unreliable outermost pixels of a neighbouring window would count as much as the reliable centre).
    """
    def taper(start: bool, end: bool) -> np.ndarray:
        h = np.hanning(tile).astype(np.float64)
        half = tile // 2
        if start:
            h[:half] = 1.0
        if end:
            h[half:] = 1.0
        return h

    # the clamp acts on each 1-D factor: clamping the 2-D product would give two overlapping windows the same minimum
    # weight wherever both are near an edge in the other direction, and the ratio between them would be lost
    ty = np.maximum(taper(edges[0], edges[1]), MIN_WEIGHT)
    tx = np.maximum(taper(edges[2], edges[3]), MIN_WEIGHT)
    return np.outer(ty, tx).astype(np.float32)


def gsd_metres(crs: Any, transform: Any, width: int, height: int) -> float:
    """Pixel size in metres (mean of x/y); a geographic CRS is measured in the UTM zone of the scene centre."""
    from pyproj import CRS, Transformer

    res_x, res_y = abs(float(transform.a)), abs(float(transform.e))
    c = CRS.from_user_input(crs)
    if not c.is_geographic:
        unit = float(c.axis_info[0].unit_conversion_factor) if c.axis_info else 1.0
        return (res_x + res_y) / 2.0 * unit
    cx, cy = transform * (width / 2.0, height / 2.0)
    zone = int((cx + 180.0) // 6.0) + 1
    utm = CRS.from_epsg((32600 if cy >= 0 else 32700) + zone)
    tr = Transformer.from_crs(c, utm, always_xy=True)
    x0, y0 = tr.transform(cx, cy)
    x1, _ = tr.transform(cx + res_x, cy)
    _, y1 = tr.transform(cx, cy + res_y)
    return (abs(x1 - x0) + abs(y1 - y0)) / 2.0


# ------------------------------------------------------------------------------------------ artifact
@dataclasses.dataclass
class Artifact:
    """A loaded package: model in eval mode, metadata, normalisation, temperature, track."""

    model: torch.nn.Module
    meta: dict[str, Any]
    norm: dict[str, tuple[float, ...]]
    temperature: Temperature
    tau: float
    track: str
    name: str


def load_artifact(directory: Path, device: torch.device | str = "cpu", *, use_temperature: bool = True) -> Artifact:
    """Load a package written by :mod:`dmgcd.package` (FP16 weights -> FP32 module on ``device``).

    Raises:
        ResumeError: files missing or the weights do not fit the model (exit 6).
    """
    from dmgcd.config import dataclass_from_dict
    from dmgcd.models.registry import build_model
    from dmgcd.train import TrainConfig

    d = Path(directory)
    for f in ("model_meta.json", "model_fp16.pt", "norm_stats.json"):
        if not (d / f).is_file():
            raise ResumeError(f"artifact {d} lacks {f}", context={"artifact": str(d), "missing": f})
    meta = json.loads((d / "model_meta.json").read_text(encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = dataclass_from_dict(TrainConfig, {k: v for k, v in meta["config"].items() if k in names})
    cfg = dataclasses.replace(cfg, pretrained=False)
    model = build_model(cfg, bldg_prior=float(meta["bldg_prior"]))
    state = torch.load(d / "model_fp16.pt", map_location="cpu", weights_only=True)
    try:
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    except RuntimeError as exc:
        raise ResumeError(f"{d / 'model_fp16.pt'} does not fit model {meta['model']}: {exc}", context={"artifact": str(d)}) from exc
    model.to(device).eval()
    stats = json.loads((d / "norm_stats.json").read_text(encoding="utf-8"))
    norm = normalization_from_stats(stats["stats"], bool(stats["use_imagenet_norm"]))
    t = meta["temperature"]
    temp = Temperature(T_dmg=float(t["T_dmg"]), T_loc=float(t["T_loc"])) if use_temperature else Temperature()
    return Artifact(model=model, meta=meta, norm=norm, temperature=temp, tau=float(meta["tau"]), track=str(meta["track_tag"]), name=d.name)


# ------------------------------------------------------------------------------------------ inference
@dataclasses.dataclass
class InferenceConfig:
    """Options of one inference run (see the module docstring)."""

    tile: int = 512
    overlap: int = 128
    batch: int = 8
    tta: bool = False
    resample_to_gsd: float | None = None
    write_probs: bool = False
    vectorize: bool = False
    debug_probs_npy: bool = False   # tests: also save the float32 probabilities (4, H, W) as probs_debug.npy


ForwardFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def _read_masked(src: Any, window: Any, bands: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(array (C,h,w), valid (h,w))``; valid = all bands' dataset masks > 0."""
    arr = src.read(bands, window=window)
    mask = src.read_masks(bands, window=window)
    return arr, (mask > 0).all(axis=0)


def _sample_windows(width: int, height: int, size: int, grid: int) -> list[tuple[int, int, int, int]]:
    w, h = min(size, width), min(size, height)
    xs = sorted({int(round(v)) for v in np.linspace(0, width - w, min(grid, max(1, width // w)))})
    ys = sorted({int(round(v)) for v in np.linspace(0, height - h, min(grid, max(1, height // h)))})
    return [(x, y, w, h) for y in ys for x in xs]


def global_norm_params(pre: Any, post: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Percentile parameters of :func:`normalize_optical` / :func:`normalize_sar` from a deterministic sample of
    windows of the whole scene (side by side), invalid pixels excluded."""
    from rasterio.windows import Window

    pre_parts, post_parts = [], []
    for x, y, w, h in _sample_windows(pre.width, pre.height, SAMPLE_WIN, SAMPLE_GRID):
        win = Window(x, y, w, h)
        a, va = _read_masked(pre, win, list(range(1, min(pre.count, 3) + 1)) if pre.count >= 3 else list(range(1, pre.count + 1)))
        b, vb = _read_masked(post, win, [1])
        valid = va & vb
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        a[:, ~valid] = np.nan
        b[:, ~valid] = np.nan
        pre_parts.append(a)
        post_parts.append(b)
    pre_s = np.concatenate([p.reshape(p.shape[0], -1) for p in pre_parts], axis=1)[:, None, :]
    post_s = np.concatenate([p.reshape(1, -1) for p in post_parts], axis=1)[:, None, :]
    if pre.dtypes[0] == "uint8":
        pre_s = np.nan_to_num(pre_s).astype(np.uint8)
    if post.dtypes[0] == "uint8":
        post_s = np.nan_to_num(post_s).astype(np.uint8)
    _, p_pre = normalize_optical(pre_s)
    _, p_post = normalize_sar(post_s)
    return p_pre, p_post


def _coverage(pre: Any, post: Any, block: int = 1024) -> float:
    """Share of valid pre pixels that also have valid post data (block-wise over the masks)."""
    from rasterio.windows import Window

    n_pre = n_both = 0
    for y in range(0, pre.height, block):
        for x in range(0, pre.width, block):
            win = Window(x, y, min(block, pre.width - x), min(block, pre.height - y))
            vp = (pre.read_masks(window=win) > 0).all(axis=0)
            vq = post.read_masks(1, window=win) > 0
            n_pre += int(vp.sum())
            n_both += int((vp & vq).sum())
    return n_both / n_pre if n_pre else 0.0


def _pad(a: np.ndarray, tile: int) -> np.ndarray:
    ph, pw = tile - a.shape[-2], tile - a.shape[-1]
    if ph <= 0 and pw <= 0:
        return a
    pad = [(0, 0)] * (a.ndim - 2) + [(0, max(0, ph)), (0, max(0, pw))]
    mode = "reflect" if min(a.shape[-2:]) > 1 else "edge"
    return np.pad(a, pad, mode=mode)


def _write_tif(path: Path, data_iter: Callable[[Any], None], profile: dict[str, Any], track: str, overviews: bool) -> None:
    import rasterio
    from rasterio.enums import Resampling

    tmp = path.with_name(path.stem + ".tmp.tif")
    with rasterio.open(tmp, "w", **profile) as dst:
        data_iter(dst)
        dst.update_tags(dmgcd_track=track)
        if overviews:
            dst.build_overviews([2, 4, 8], Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
    tmp.replace(path)


def run_inference(pre_path: Path, post_path: Path, forward: ForwardFn, out: Path, *, norm: dict[str, tuple[float, ...]],
                  temperature: Temperature, tau: float, track: str, gsd_range: tuple[float, float] | None,
                  cfg: InferenceConfig, device: torch.device | str = "cpu", artifact_name: str = "") -> dict[str, Any]:
    """Run the whole pipeline (steps 2–8) with ``forward(pre_n, post_n) -> (loc logits (B,H,W), dmg logits (B,3,H,W))``.

    Returns:
        the ``summary.json`` content.

    Raises:
        DataIntegrityError: post covers < 10 % of the pre grid, unreadable rasters.
        DiskBudgetError: not enough space for the accumulators.
    """
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    if cfg.overlap < 0 or cfg.overlap >= cfg.tile:
        raise ValueError(f"overlap must be in [0, tile), got {cfg.overlap} for tile {cfg.tile}")
    warnings: list[str] = []
    memmaps: list[Path] = []
    with ExitStack() as stack:
        pre_ds = stack.enter_context(rasterio.open(pre_path))
        post_ds = stack.enter_context(rasterio.open(post_path))
        if pre_ds.crs is None:
            raise DataIntegrityError(f"{pre_path} has no CRS", context={"pre": str(pre_path)})
        if pre_ds.count < 3:
            raise DataIntegrityError(f"{pre_path}: optical pre needs >= 3 bands, has {pre_ds.count}", context={"pre": str(pre_path)})
        grid_crs, grid_transform, gw, gh = pre_ds.crs, pre_ds.transform, pre_ds.width, pre_ds.height
        gsd = gsd_metres(grid_crs, grid_transform, gw, gh)
        if cfg.resample_to_gsd is not None:
            from pyproj import CRS
            from rasterio.warp import calculate_default_transform

            target_crs = grid_crs
            c = CRS.from_user_input(grid_crs)
            if c.is_geographic:
                cx, cy = grid_transform * (gw / 2.0, gh / 2.0)
                target_crs = rasterio.crs.CRS.from_epsg((32600 if cy >= 0 else 32700) + int((cx + 180.0) // 6.0) + 1)
            grid_transform, gw, gh = calculate_default_transform(pre_ds.crs, target_crs, pre_ds.width, pre_ds.height, *pre_ds.bounds,
                                                                 resolution=float(cfg.resample_to_gsd))
            grid_crs = target_crs
            pre = stack.enter_context(WarpedVRT(pre_ds, crs=grid_crs, transform=grid_transform, width=gw, height=gh, resampling=Resampling.bilinear))
            gsd = float(cfg.resample_to_gsd)
        else:
            pre = pre_ds
        same = post_ds.crs == grid_crs and post_ds.transform == grid_transform and (post_ds.width, post_ds.height) == (gw, gh)
        post = post_ds if same else stack.enter_context(
            WarpedVRT(post_ds, crs=grid_crs, transform=grid_transform, width=gw, height=gh, resampling=Resampling.bilinear))
        if gsd_range is not None:
            lo, hi = 0.8 * gsd_range[0], 1.25 * gsd_range[1]
            if not lo <= gsd <= hi:
                warnings.append(f"GSD {gsd:.3f} m poza rozkładem treningowym [{lo:.3f}, {hi:.3f}] m")
        cov = _coverage(pre, post)
        if cov < COVERAGE_FAIL:
            raise DataIntegrityError(f"post covers {cov:.1%} of the pre grid (< {COVERAGE_FAIL:.0%})", context={"coverage": cov})
        if cov < COVERAGE_WARN:
            warnings.append(f"post covers only {cov:.1%} of the pre grid")
        for w in warnings:
            log.warning(w)
        p_pre, p_post = global_norm_params(pre, post)

        tile, stride = int(cfg.tile), int(cfg.tile - cfg.overlap)
        need_gb = 5 * 4 * gw * gh / 1e9
        require_free_gb(out, need_gb + 0.5)
        acc_path, w_path = out / "acc_probs.f32", out / "acc_weights.f32"
        memmaps = [acc_path, w_path]
        acc = np.memmap(acc_path, dtype=np.float32, mode="w+", shape=(4, gh, gw))
        wsum = np.memmap(w_path, dtype=np.float32, mode="w+", shape=(gh, gw))
        weights: dict[tuple[bool, bool, bool, bool], np.ndarray] = {}
        mean_pre = np.asarray(norm["pre_mean"], np.float32).reshape(3, 1, 1)
        std_pre = np.asarray(norm["pre_std"], np.float32).reshape(3, 1, 1)
        mean_post = np.asarray(norm["post_mean"], np.float32).reshape(1, 1, 1)
        std_post = np.asarray(norm["post_std"], np.float32).reshape(1, 1, 1)
        wins = [(x, y) for y in window_starts(gh, tile, stride) for x in window_starts(gw, tile, stride)]
        pre_bands = [1, 2, 3]
        n_done = 0
        for i in range(0, len(wins), max(1, int(cfg.batch))):
            chunk = wins[i:i + int(cfg.batch)]
            pre_b, post_b, sizes = [], [], []
            for x, y in chunk:
                w, h = min(tile, gw - x), min(tile, gh - y)
                win = Window(x, y, w, h)
                a = pre.read(pre_bands, window=win)
                b = post.read([1], window=win)
                a8, _ = normalize_optical(a, pre.nodata, p_pre)
                b8, _ = normalize_sar(b, post.nodata, p_post)
                a8, b8 = _pad(a8, tile), _pad(b8, tile)
                pre_b.append((a8.astype(np.float32) / 255.0 - mean_pre) / std_pre)
                post_b.append((b8.astype(np.float32) / 255.0 - mean_post) / std_post)
                sizes.append((x, y, w, h))
            pre_t = torch.from_numpy(np.stack(pre_b)).to(device).contiguous(memory_format=torch.channels_last)
            post_t = torch.from_numpy(np.stack(post_b)).to(device).contiguous(memory_format=torch.channels_last)
            with torch.inference_mode():
                names = TTA_TRANSFORMS if cfg.tta else ("identity",)
                q_sum = s_sum = None
                for t in names:
                    loc, dmg = forward(apply_tta(pre_t, t), apply_tta(post_t, t))
                    q, s = probs_from_logits(apply_tta(loc, t), apply_tta(dmg, t), temperature)
                    q_sum = q if q_sum is None else q_sum + q
                    s_sum = s if s_sum is None else s_sum + s
                q_np = (q_sum / len(names)).float().cpu().numpy()
                s_np = (s_sum / len(names)).float().cpu().numpy()
            for k, (x, y, w, h) in enumerate(sizes):
                edges = (y == 0, y + tile >= gh, x == 0, x + tile >= gw)
                wt = weights.get(edges)
                if wt is None:
                    wt = weights[edges] = hann_weights(tile, edges)
                wt = wt[:h, :w]
                acc[0, y:y + h, x:x + w] += q_np[k, :h, :w] * wt
                acc[1:, y:y + h, x:x + w] += s_np[k, :, :h, :w] * wt
                wsum[y:y + h, x:x + w] += wt
            n_done += len(chunk)
        acc.flush()
        wsum.flush()

        profile = {"driver": "GTiff", "dtype": "uint8", "count": 1, "width": gw, "height": gh, "crs": grid_crs,
                   "transform": grid_transform, "nodata": NODATA, "compress": "deflate", "tiled": True,
                   "blockxsize": 512, "blockysize": 512}
        counts = np.zeros(4, dtype=np.int64)
        rows = 512

        def class_block(y0: int, y1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            win = Window(0, y0, gw, y1 - y0)
            valid = ((pre.read_masks(pre_bands, window=win) > 0).all(axis=0)) & (post.read_masks(1, window=win) > 0)
            p = acc[:, y0:y1] / np.maximum(wsum[y0:y1], MIN_WEIGHT)
            cls = np.where(p[0] < tau, 0, np.argmax(p[1:], axis=0) + 1).astype(np.uint8)
            cls[~valid] = NODATA
            return cls, p, valid

        def write_classes(dst: Any) -> None:
            for y0 in range(0, gh, rows):
                y1 = min(gh, y0 + rows)
                cls, _, _ = class_block(y0, y1)
                counts[:] += np.bincount(cls[cls != NODATA].ravel(), minlength=4)[:4]
                dst.write(cls[None], window=Window(0, y0, gw, y1 - y0))

        _write_tif(out / "damage_class.tif", write_classes, profile, track, overviews=True)
        files = ["damage_class.tif"]
        if cfg.write_probs:
            for band, name in enumerate(("building", "intact", "damaged", "destroyed")):
                def write_prob(dst: Any, band: int = band) -> None:
                    for y0 in range(0, gh, rows):
                        y1 = min(gh, y0 + rows)
                        _, p, valid = class_block(y0, y1)
                        v = np.round(np.clip(p[band], 0, 1) * 254.0).astype(np.uint8)  # 0..254, 255 = nodata
                        v[~valid] = NODATA
                        dst.write(v[None], window=Window(0, y0, gw, y1 - y0))
                _write_tif(out / f"prob_{name}.tif", write_prob, profile, track, overviews=False)
                files.append(f"prob_{name}.tif")
        if cfg.debug_probs_npy:
            np.save(out / "probs_debug.npy", np.asarray(acc) / np.maximum(np.asarray(wsum), MIN_WEIGHT))
        pixel_area = gsd * gsd
        n_components = None
        if cfg.vectorize:
            n_components = _vectorize(out, acc, wsum, grid_crs, grid_transform, gw, gh, pixel_area)
            files.append("components.geojson")
        acc = wsum = None  # release the memmaps (Windows cannot delete mapped files)
        gc.collect()
    for m in memmaps:
        m.unlink()
    summary = {
        "artifact": artifact_name, "track": track, "pre": str(pre_path), "post": str(post_path), "grid": {"width": gw, "height": gh,
        "crs": str(grid_crs), "transform": list(grid_transform)[:6]}, "gsd_m": gsd, "coverage": cov, "tile": tile, "overlap": int(cfg.overlap),
        "windows": n_done, "tta": bool(cfg.tta), "temperature": {"T_dmg": temperature.T_dmg, "T_loc": temperature.T_loc}, "tau": tau,
        "pixels": {CLASS_NAMES[k]: int(counts[k]) for k in range(4)},
        "area_m2": {CLASS_NAMES[k]: float(counts[k]) * pixel_area for k in range(4)},
        "n_components": n_components, "warnings": warnings, "files": files, "seconds": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(out / "summary.json", summary)
    return summary


def _vectorize(out: Path, acc: np.ndarray, wsum: np.ndarray, crs: Any, transform: Any, gw: int, gh: int, pixel_area: float) -> int:
    """``components.geojson`` from the class raster just written (8-connected regions of class >= 1)."""
    import rasterio
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from scipy import ndimage
    from shapely.geometry import mapping, shape

    with rasterio.open(out / "damage_class.tif") as ds:
        cls = ds.read(1)
    fg = (cls >= 1) & (cls <= 3)
    labels, n = ndimage.label(fg, structure=np.ones((3, 3), dtype=np.int32))
    feats = []
    if n:
        p_bld = np.asarray(acc[0]) / np.maximum(np.asarray(wsum), MIN_WEIGHT)
        idx = labels[fg]
        area = np.bincount(idx, minlength=n + 1)
        hist = np.bincount(idx * 4 + cls[fg].astype(np.int64), minlength=(n + 1) * 4).reshape(n + 1, 4)
        mean_p = np.bincount(idx, weights=p_bld[fg], minlength=n + 1) / np.maximum(area, 1)
        tol = 0.5 * abs(float(transform.a))
        for geom, value in shapes(labels.astype(np.int32), mask=fg, connectivity=8, transform=transform):
            lab = int(value)
            g = shape(geom).simplify(tol, preserve_topology=True)
            g4326 = transform_geom(crs, "EPSG:4326", mapping(g))
            feats.append({"type": "Feature", "geometry": g4326, "properties": {
                "component_id": lab, "class": CLASS_NAMES[int(hist[lab].argmax())], "class_id": int(hist[lab].argmax()),
                "mean_prob_building": round(float(mean_p[lab]), 4), "area_m2": round(float(area[lab]) * pixel_area, 2)}})
    fc = {"type": "FeatureCollection", "name": "dmgcd_components", "crs_note": "EPSG:4326 (lon, lat)",
          "note": "component = connected region of predicted building pixels (adjacent buildings merge), not a building",
          "features": feats}
    tmp = out / "components.geojson.tmp"
    tmp.write_text(json.dumps(fc), encoding="utf-8")
    tmp.replace(out / "components.geojson")
    return len(feats)


def _model_forward(art: Artifact, device: torch.device) -> ForwardFn:
    amp = torch.float16 if device.type == "cuda" else None

    def fwd(pre: torch.Tensor, post: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if amp is not None:
            with torch.autocast(device_type="cuda", dtype=amp):
                o = art.model(pre, post)
        else:
            o = art.model(pre, post)
        return o["loc"].float()[:, 0], o["dmg"].float()
    return fwd


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.infer", description=__doc__.splitlines()[0])
    p.add_argument("--pre", type=Path, required=True)
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--no-temperature", action="store_true")
    p.add_argument("--resample-to-gsd", type=float, default=None)
    p.add_argument("--write-probs", action="store_true")
    p.add_argument("--vectorize", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="infer")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    for f in (args.pre, args.post):
        if not Path(f).is_file():
            raise DataIntegrityError(f"input raster not found: {f}", context={"path": str(f)})
    device = resolve_device(str(args.device))
    art = load_artifact(Path(args.artifact), device, use_temperature=not args.no_temperature)
    meta = art.meta
    cfg = InferenceConfig(tile=args.tile, overlap=args.overlap, batch=args.batch, tta=args.tta, resample_to_gsd=args.resample_to_gsd,
                          write_probs=args.write_probs, vectorize=args.vectorize)
    if args.tta:
        log.warning("--tta flips the SAR image, which is not flip-invariant; Stage 5 measured a lower score with TTA")
    gsd = meta.get("gsd_m", {})
    try:
        summary = run_inference(args.pre, args.post, _model_forward(art, device), out, norm=art.norm, temperature=art.temperature,
                                tau=art.tau, track=art.track, gsd_range=(float(gsd["p5"]), float(gsd["p95"])) if gsd else None,
                                cfg=cfg, device=device, artifact_name=art.name)
    except DmgcdError as exc:
        left = [str(p) for p in (out / "acc_probs.f32", out / "acc_weights.f32") if p.exists()]
        if left:
            exc.context["memmaps_left"] = left
        raise
    lines = [f"infer {args.pre.name} + {args.post.name}: {summary['grid']['width']}x{summary['grid']['height']} px, GSD {summary['gsd_m']:.3f} m, "
             f"coverage {summary['coverage']:.1%}, {summary['windows']} windows, {summary['seconds']} s",
             "  pixels " + ", ".join(f"{k} {v:,}" for k, v in summary["pixels"].items())]
    lines += [f"  WARNING {w}" for w in summary["warnings"]]
    return CliResult(status="OK", details=summary, summary=lines)


if __name__ == "__main__":
    raise SystemExit(main())
