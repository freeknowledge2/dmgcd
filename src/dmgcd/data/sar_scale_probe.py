"""Which radiometric scale do the 8-bit BRIGHT post (SAR) tiles use? (research protocol, gate G2, physical SAR audit)

``python -m dmgcd.data.sar_scale_probe --tiles <tiles_root> [--split train] [--max-tiles 300] --out <dir>``

BRIGHT documents only "terrain-corrected amplitude, pre-processed with the data provider's recommended method,
converted to 8 bit" (arXiv 2501.06019) — linear amplitude and a dB stretch are both possible, and the SAR
augmentation (``sar_aug_mode``) is only physical for one of them. The probe measures, on valid pixels (value > 0) of
a deterministic, event-stratified sample of tiles:

* per tile: skewness of the values ``v`` (and of ``log v``, informative);
* the pooled histogram (256 bins) and its percentiles, the share of saturated (255) pixels.

Heuristic verdict (stated as such in the report), calibrated on simulated scenes (log-normal texture sigma 0.5-1.5
x Gamma speckle L = 1-4, 1-99 % stretch to 8 bit): a linear AMPLITUDE stretch gives a right-skewed distribution
(median per-tile skew(v) 0.7-2.2), a dB stretch a near-symmetric or left-skewed one (-0.7 to 0). Rule:
median skew(v) >= 0.7 -> ``LINEAR_AMPLITUDE_LIKE`` (``legacy`` SAR augmentation is the physical one);
<= 0.3 -> ``DB_LIKE`` (``physical_db``); in between ``UNDETERMINED`` (use ``sar_aug_mode: none`` for the diagnostic
round). skew(log v) is reported for information only.

Exit codes: 0 OK, 3 data, 1 other.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging

__all__ = ["tile_stats", "verdict", "summarise", "main"]

log = logging.getLogger(__name__)

AMPLITUDE_SKEW_MIN = 0.7
DB_SKEW_MAX = 0.3


def _skew(x: np.ndarray) -> float:
    if x.size < 3:
        return math.nan
    s = float(x.std())
    return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 0 else math.nan


def tile_stats(post: np.ndarray) -> dict[str, float]:
    """Skewness of ``v`` and ``log v`` over the valid (> 0) pixels of one uint8 SAR tile, plus counts."""
    v = np.asarray(post).reshape(-1)
    v = v[v > 0].astype(np.float64)
    return {"n_valid": int(v.size), "skew_v": _skew(v), "skew_log_v": _skew(np.log(v)) if v.size else math.nan,
            "saturated": float((v >= 255).mean()) if v.size else math.nan}


def verdict(median_skew_v: float) -> str:
    """``LINEAR_AMPLITUDE_LIKE``, ``DB_LIKE`` or ``UNDETERMINED`` from the median per-tile skewness of ``v``."""
    if not math.isfinite(median_skew_v):
        return "UNDETERMINED"
    if median_skew_v >= AMPLITUDE_SKEW_MIN:
        return "LINEAR_AMPLITUDE_LIKE"
    if median_skew_v <= DB_SKEW_MAX:
        return "DB_LIKE"
    return "UNDETERMINED"


def summarise(rows: Sequence[dict[str, Any]], hist: np.ndarray) -> dict[str, Any]:
    """Pooled statistics and the verdict from per-tile rows and the pooled 256-bin histogram.

    Raises:
        DataIntegrityError: no tile with valid pixels.
    """
    ok = [r for r in rows if r["n_valid"] > 0 and math.isfinite(r["skew_v"])]
    if not ok:
        raise DataIntegrityError("sar_scale_probe: no tile with valid SAR pixels", context={"tiles": len(rows)})
    sv = float(np.median([r["skew_v"] for r in ok]))
    sl = float(np.median([r["skew_log_v"] for r in ok if math.isfinite(r["skew_log_v"])]))
    h = np.asarray(hist, dtype=np.float64)
    valid = h[1:]
    cdf = np.cumsum(valid) / max(valid.sum(), 1.0)
    pct = {f"p{q}": int(np.searchsorted(cdf, q / 100.0) + 1) for q in (1, 5, 25, 50, 75, 95, 99)}
    per_event: dict[str, dict[str, float]] = {}
    for ev in sorted({r.get("event", "") for r in ok}):
        sub = [r for r in ok if r.get("event", "") == ev]
        per_event[ev] = {"n_tiles": len(sub), "median_skew_v": float(np.median([r["skew_v"] for r in sub])),
                         "median_skew_log_v": float(np.median([r["skew_log_v"] for r in sub]))}
    return {"n_tiles": len(ok), "median_skew_v": sv, "median_skew_log_v": sl, "verdict": verdict(sv), "percentiles": pct,
            "zero_share": float(h[0] / max(h.sum(), 1.0)), "saturated_share": float(h[255] / max(valid.sum(), 1.0)),
            "per_event": per_event, "histogram": [int(x) for x in h],
            "thresholds": {"amplitude_skew_min": AMPLITUDE_SKEW_MIN, "db_skew_max": DB_SKEW_MAX},
            "recommended_sar_aug_mode": {"LINEAR_AMPLITUDE_LIKE": "legacy", "DB_LIKE": "physical_db"}.get(verdict(sv), "none")}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.sar_scale_probe", description=__doc__.splitlines()[0])
    p.add_argument("--tiles", type=Path, required=True, help="tiles root (manifest_tiles.parquet inside)")
    p.add_argument("--split", default="train")
    p.add_argument("--max-tiles", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="sar_scale_probe")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    from dmgcd.data.dataset import BrightTileDataset
    from dmgcd.stress import stratified_subsample

    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    ds = BrightTileDataset(args.tiles, args.tiles / "manifest_tiles.parquet", [args.split], cpu_geom_aug=False, return_meta=True,
                           allow_ood=args.split == "ood_test", seed=args.seed)
    pick = set(stratified_subsample(ds.frame, args.max_tiles, seed=args.seed))
    rows, hist = [], np.zeros(256, dtype=np.int64)
    for i, tid in enumerate(ds.frame["tile_id"].astype(str)):
        if tid not in pick:
            continue
        item = ds[i]
        post = item["post"].numpy()
        hist += np.bincount(post.reshape(-1), minlength=256)
        rows.append({"tile_id": tid, "event": str(item["meta"]["event"]), **tile_stats(post)})
    res = summarise(rows, hist)
    res.update(split=args.split, tiles_root=str(args.tiles))
    atomic_write_json(Path(args.out) / "sar_scale.json", res)
    summary = [f"sar_scale_probe {args.split}: {res['n_tiles']} tiles, median skew(v) {res['median_skew_v']:.2f}, "
               f"median skew(log v) {res['median_skew_log_v']:.2f} -> {res['verdict']} (heuristic); "
               f"recommended sar_aug_mode: {res['recommended_sar_aug_mode']}; percentiles {res['percentiles']}"]
    return CliResult(status=res["verdict"], details={k: v for k, v in res.items() if k != "histogram"}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
