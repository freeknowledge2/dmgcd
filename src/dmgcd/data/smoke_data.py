"""Stage 2 smoke test: loader throughput, augmentation sanity statistics and a visual grid.

``python -m dmgcd.data.smoke_data --tiles <dir> --out reports/smoke_data [--device cuda:0|cpu] [--batches 200]``

1. Throughput: (a) loader alone with 2 and 4 workers, (b) loader (2 workers) + :class:`GpuPairAugment` on
   ``--device`` -> tiles/s (median of 3 repetitions after a 20-batch warm-up).
2. Statistics: mask values; class pixel shares in sampled batches vs the train manifest; without
   augmentation (stats.json normalisation) |mean| <= 0.2 and std in [0.8, 1.2] per channel on train; with
   augmentation no NaN/Inf and the (dx, dy) histogram covering +-max_shift_px.
3. ``grid.png``: 8 rows x [pre, post, mask over pre (1 green, 2 orange, 3 red, 255 grey), pre after
   augmentation, post after augmentation with the (dx, dy) arrow].
4. ``report.json``. Gate (CUDA only): (b) with 2 workers >= 100 tiles/s, else QualityGateError (exit 8).
   Non-finite augmented values are a QualityGateError on any device. On CPU the report has no gate.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dmgcd.data.augmentations import AugConfig, GpuPairAugment, load_aug_config
from dmgcd.data.loaders import LoaderSpec, build_eval_loader, build_train_loader, to_device
from dmgcd.errors import CliResult, QualityGateError, cli_entry
from dmgcd.io_utils import atomic_write_bytes, atomic_write_json
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import project_root

__all__ = ["THROUGHPUT_GATE", "measure_throughput", "random_subset_loader", "normalized_channel_stats", "render_grid", "run_smoke", "main"]

log = logging.getLogger(__name__)

THROUGHPUT_GATE = 100.0  # tiles/s, loader + GPU augmentation, 2 workers, batch 8
_PALETTE = {1: (0.1, 0.8, 0.1), 2: (1.0, 0.55, 0.0), 3: (0.9, 0.05, 0.05), 255: (0.5, 0.5, 0.5)}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_throughput(loader: Any, *, batches: int, warmup: int, repeats: int, aug: GpuPairAugment | None, device: torch.device) -> dict[str, Any]:
    """Tiles/s over ``batches`` batches after ``warmup``, ``repeats`` times; returns runs and the median.

    The warmup phase (worker start-up plus the first, possibly cold, reads) is timed separately as
    ``warmup_s`` / ``warmup_tiles_per_s``.
    """
    runs = []
    t_warm = time.perf_counter()
    it = iter(loader)
    n_warm = 0
    for _ in range(warmup):
        b = next(it)
        n_warm += int(b["pre"].shape[0])
        if aug is not None:
            aug(to_device(b, device), train=True)
    _sync(device)
    warmup_s = time.perf_counter() - t_warm
    for _ in range(repeats):
        n = 0
        t0 = time.perf_counter()
        for _ in range(batches):
            b = next(it)
            n += int(b["pre"].shape[0])
            if aug is not None:
                aug(to_device(b, device), train=True)
        _sync(device)
        runs.append(n / (time.perf_counter() - t0))
    return {
        "runs_tiles_per_s": runs,
        "median_tiles_per_s": statistics.median(runs),
        "batches": batches,
        "warmup": warmup,
        "warmup_s": warmup_s,
        "warmup_tiles_per_s": n_warm / warmup_s if warmup_s > 0 and n_warm else None,
    }


def random_subset_loader(dataset: Any, n_tiles: int, batch_size: int, seed: int) -> DataLoader:
    """Single-process loader over ``n_tiles`` tiles drawn uniformly without replacement (seeded)."""
    n = min(int(n_tiles), len(dataset))
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(int(seed)))[:n].sort().values.tolist()
    return DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=False, num_workers=0)


def normalized_channel_stats(loader: Any, aug: GpuPairAugment, device: torch.device, batches: int) -> dict[str, Any]:
    """Per-channel mean/std of eval-mode (no augmentation) normalised pre/post over ``batches`` batches."""
    sums = {"pre": None, "post": None}
    sq = {"pre": None, "post": None}
    count = 0
    for i, b in enumerate(loader):
        if i >= batches:
            break
        out = aug(to_device(b, device), train=False)
        for k in ("pre", "post"):
            x = out[k].double()
            s, s2 = x.sum(dim=(0, 2, 3)), (x * x).sum(dim=(0, 2, 3))
            sums[k] = s if sums[k] is None else sums[k] + s
            sq[k] = s2 if sq[k] is None else sq[k] + s2
        count += out["pre"].shape[0] * out["pre"].shape[2] * out["pre"].shape[3]
    res: dict[str, Any] = {"pixels_per_channel": int(count)}
    for k in ("pre", "post"):
        mean = sums[k] / count
        std = torch.sqrt((sq[k] / count - mean**2).clamp_min(0.0))
        res[k] = {"mean": mean.tolist(), "std": std.tolist()}
    return res


def _overlay(pre: np.ndarray, mask: np.ndarray) -> np.ndarray:
    img = pre.astype(np.float32).copy()
    for value, color in _PALETTE.items():
        sel = mask == value
        img[sel] = 0.5 * img[sel] + 0.5 * np.array(color, dtype=np.float32)
    return img


def render_grid(raw: dict[str, Any], aug_out: dict[str, Any], aug: GpuPairAugment, rows: int = 8) -> bytes:
    """PNG bytes of the visual grid (rows x 5 columns)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(rows, int(raw["pre"].shape[0]))
    pre_raw = raw["pre"][:n].permute(0, 2, 3, 1).cpu().numpy() / 255.0
    post_raw = raw["post"][:n, 0].cpu().numpy() / 255.0
    mask = raw["mask"][:n].cpu().numpy()
    pre_aug = (aug_out["pre"][:n] * aug.pre_std + aug.pre_mean).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    post_aug = (aug_out["post"][:n] * aug.post_std + aug.post_mean).clamp(0, 1)[:, 0].cpu().numpy()
    mask_aug = aug_out["mask"][:n].cpu().numpy()
    dx = aug_out["aug_params"]["dx"][:n].cpu().numpy()
    dy = aug_out["aug_params"]["dy"][:n].cpu().numpy()
    fig, axes = plt.subplots(n, 5, figsize=(15, 3 * n), squeeze=False)
    titles = ["pre", "post", "mask on pre", "pre (aug)", "post (aug) + shift"]
    for r in range(n):
        h, w = post_aug[r].shape
        panels = [pre_raw[r], post_raw[r], _overlay(pre_raw[r], mask[r]), _overlay(pre_aug[r], mask_aug[r]), post_aug[r]]
        for c, img in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c])
        ax = axes[r][4]
        cx, cy = w / 2.0, h / 2.0
        ax.annotate("", xy=(cx + dx[r], cy + dy[r]), xytext=(cx, cy), arrowprops={"arrowstyle": "->", "color": "yellow", "lw": 2})
        ax.text(4, 14, f"dx={dx[r]:+.2f} dy={dy[r]:+.2f} px", color="yellow", fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60)
    plt.close(fig)
    return buf.getvalue()


def run_smoke(
    tiles: Path,
    out: Path,
    *,
    device: str,
    batches: int,
    cfg: AugConfig,
    workers: tuple[int, ...] = (2, 4),
    repeats: int = 3,
    warmup: int = 20,
    stat_batches: int = 25,
    max_items: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the smoke test; writes ``grid.png`` and returns the report dict (gate evaluated by the caller)."""
    dev = torch.device(device)
    tiles = Path(tiles)
    stats = json.loads((tiles / "stats.json").read_text(encoding="utf-8"))
    spec = LoaderSpec(tiles_root=tiles, train_splits=["train"], eval_splits=["train"], max_items=max_items)
    report: dict[str, Any] = {"device": str(dev), "batch_size": cfg.loader.batch_size, "tiles_root": str(tiles), "throughput": {}}

    for nw in workers:
        cfg.loader.num_workers = nw
        loader = build_train_loader(cfg, spec, rank=0, world_size=1, procs_per_node=1, seed=seed)
        report["throughput"][f"loader_workers_{nw}"] = measure_throughput(loader, batches=batches, warmup=warmup, repeats=repeats, aug=None, device=dev)
        log.info("loader workers=%d: %.1f tiles/s", nw, report["throughput"][f"loader_workers_{nw}"]["median_tiles_per_s"])
        del loader

    cfg.loader.num_workers = 2
    aug = GpuPairAugment(cfg, stats, cfg.use_imagenet_norm, seed=seed, device=dev)
    loader = build_train_loader(cfg, spec, rank=0, world_size=1, procs_per_node=1, seed=seed)
    report["throughput"]["loader_plus_gpu_aug_workers_2"] = measure_throughput(loader, batches=batches, warmup=warmup, repeats=repeats, aug=aug, device=dev)
    log.info("loader + aug workers=2: %.1f tiles/s", report["throughput"]["loader_plus_gpu_aug_workers_2"]["median_tiles_per_s"])

    # augmentation statistics on sampled batches
    it = iter(loader)
    mask_values: set[int] = set()
    cls = np.zeros(5, dtype=np.float64)
    dxs, dys, nonfinite = [], [], 0
    first_raw, first_out = None, None
    for i in range(stat_batches):
        raw = next(it)
        out_b = aug(to_device(raw, dev), train=True)
        if i == 0:
            first_raw, first_out = raw, out_b
        m = raw["mask"].numpy()
        mask_values |= set(np.unique(m).tolist())
        cls += np.array([(m == v).sum() for v in (0, 1, 2, 3, 255)], dtype=np.float64)
        nonfinite += int((~torch.isfinite(out_b["pre"])).sum() + (~torch.isfinite(out_b["post"])).sum())
        dxs += out_b["aug_params"]["dx"].cpu().tolist()
        dys += out_b["aug_params"]["dy"].cpu().tolist()
    del loader
    ds_frac = None
    probe = build_eval_loader(cfg, spec, rank=0, world_size=1, procs_per_node=1, seed=seed)
    ds_frac = probe.dataset.class_pixel_fractions()
    shift = cfg.misreg.max_shift_px
    moved = [v for v in dxs + dys if v != 0.0]
    hist, edges = np.histogram(np.array(dxs + dys), bins=16, range=(-shift, shift))
    report["augmentation"] = {
        "mask_values": sorted(mask_values),
        "sampled_class_pixel_share": dict(zip(["px_0", "px_1", "px_2", "px_3", "px_255"], (cls / cls.sum()).tolist())),
        "manifest_train_class_pixel_share": ds_frac,
        "nonfinite_values": nonfinite,
        "shift_histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
        "shift_min": min(moved) if moved else 0.0,
        "shift_max": max(moved) if moved else 0.0,
    }

    # normalisation check without augmentation (stats.json for both pre and post) on a uniformly random
    # tile subset: the eval loader walks the manifest in order, so its first batches come from one event
    stat_aug = GpuPairAugment(cfg, stats, use_imagenet_norm=False, seed=seed, device=dev)
    norm_loader = random_subset_loader(probe.dataset, stat_batches * cfg.loader.eval_batch_size, cfg.loader.eval_batch_size, seed)
    norm = normalized_channel_stats(norm_loader, stat_aug, dev, batches=stat_batches)
    norm["sample"] = "uniform_random_tiles"
    del probe, norm_loader
    means = norm["pre"]["mean"] + norm["post"]["mean"]
    stds = norm["pre"]["std"] + norm["post"]["std"]
    report["normalization_no_aug"] = norm
    report["checks"] = {
        "mask_values_valid": mask_values <= {0, 1, 2, 3, 255},
        "norm_mean_abs_le_0_2": all(abs(v) <= 0.2 for v in means),
        "norm_std_in_0_8_1_2": all(0.8 <= v <= 1.2 for v in stds),
        "aug_finite": nonfinite == 0,
        "shift_hist_covers_range": bool(moved) and min(moved) <= -0.75 * shift and max(moved) >= 0.75 * shift,
    }
    assert first_raw is not None and first_out is not None
    atomic_write_bytes(Path(out) / "grid.png", render_grid(first_raw, first_out, aug))
    tput = report["throughput"]["loader_plus_gpu_aug_workers_2"]["median_tiles_per_s"]
    if dev.type == "cuda":
        report["gate"] = {"threshold_tiles_per_s": THROUGHPUT_GATE, "value": tput, "pass": tput >= THROUGHPUT_GATE}
        report["status"] = "PASS" if tput >= THROUGHPUT_GATE and nonfinite == 0 else "FAIL"
    else:
        report["gate"] = None
        report["status"] = "REPORT_ONLY" if nonfinite == 0 else "FAIL"
    return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.smoke_data", description=__doc__.splitlines()[0])
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/smoke_data"))
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--stat-batches", type=int, default=25)
    p.add_argument("--workers", default="2,4", help="comma separated worker counts for the loader-only measurement")
    p.add_argument("--aug-config", type=Path, default=None, help="default: <repo>/configs/aug.yaml")
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="smoke_data")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; QualityGateError (exit 8) when the CUDA gate fails or augmentation yields NaN/Inf."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    cfg = load_aug_config(args.aug_config or project_root() / "configs" / "aug.yaml")
    workers = tuple(int(w) for w in str(args.workers).split(",") if w.strip())
    report = run_smoke(
        args.tiles, args.out, device=args.device, batches=args.batches, cfg=cfg, workers=workers,
        repeats=args.repeats, warmup=args.warmup, stat_batches=args.stat_batches, max_items=args.max_items, seed=args.seed,
    )
    atomic_write_json(Path(args.out) / "smoke_report.json", report)
    t = report["throughput"]
    summary = [
        f"smoke_data: {report['status']} on {report['device']}",
        *[f"  {k}: {v['median_tiles_per_s']:.1f} tiles/s (warmup {v['warmup']} batches in {v['warmup_s']:.1f} s)" for k, v in t.items()],
        f"  checks: {report['checks']}",
        f"  -> {Path(args.out) / 'smoke_report.json'}, {Path(args.out) / 'grid.png'}",
    ]
    if report["status"] == "FAIL":
        for line in summary:
            print(line)  # final CLI summary (allowed by the contract)
        raise QualityGateError(
            f"smoke_data FAIL: gate {report['gate']}, non-finite values {report['augmentation']['nonfinite_values']}",
            context={"gate": report["gate"], "checks": report["checks"]},
        )
    return CliResult(status=report["status"], details={"throughput": t, "checks": report["checks"], "gate": report["gate"]}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
