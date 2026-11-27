"""BRIGHT inventory: triplets from the archive listings + per-mask statistics from local target.zip.

``python -m dmgcd.data.inventory --config configs/data_bright.yaml --out <work_dir>/meta``

1. Member lists of the three archives (central directories; pre/post remotely in stream mode). Every
   name must match ``filename_regex`` with the kind of its archive, otherwise DataIntegrityError with up
   to 20 examples. Members are grouped by ``(event, idx)``; incomplete triplets go to ``excluded.csv``
   (reason ``incomplete_triplet``). An event outside ``event_types`` -> DataIntegrityError.
2. Each mask of the LOCAL ``target.zip`` (``Pool(workers)``, every worker opens its own ZipFile): shape,
   CRS (EPSG), transform, bounds, unique values (outside ``class_values`` -> DataIntegrityError listing
   files and values), pixels per class, building components (8-connectivity), centroid.
3. Metric frame per event (:mod:`dmgcd.data.geo`): footprint bbox ``bm_*`` and centroid ``cx_m/cy_m`` in
   the event's metric CRS ``metric_epsg``, ground sampling distance ``gsd_m``.
4. Counts are compared with ``configs/bright_expectations.yaml`` (the plan's verified facts: 14 events,
   4246 complete triplets, per-event counts) when it describes ``hf_repo``; any difference -> status
   ``MISMATCH``, exit 3, after all outputs are written. Mask shapes/dtypes are recorded in the report.
5. Outputs in ``--out``: ``manifest_raw.parquet``, ``excluded.csv``, ``class_hist_event.csv``,
   ``inventory_report.json`` (+ ``report.json``). Pre/post georeferencing is NOT read here (network cost);
   its agreement with the target grid is asserted during tiling.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from dmgcd.config import load_yaml_config
from dmgcd.data.bright_preflight import BrightExpectations
from dmgcd.data.bright_source import KINDS, BrightDataConfig, BrightSource, decode_geotiff, load_bright_config
from dmgcd.data.geo import bounds_center_lonlat, bounds_to_metric, event_metric_epsg
from dmgcd.data.tables import atomic_write_csv, atomic_write_parquet
from dmgcd.errors import CliResult, DataIntegrityError, DmgcdError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.logging_utils import setup_logging
from dmgcd.platform_utils import cpu_count_effective, project_root

__all__ = [
    "MAX_EXAMPLES",
    "TRANSFORM_COLS",
    "parse_listing",
    "build_triplets",
    "mask_stats",
    "analyze_targets",
    "add_metric_frame",
    "build_manifest",
    "class_hist_by",
    "compare_with_expectations",
    "default_expectations",
    "run_inventory",
    "main",
]

log = logging.getLogger(__name__)

MAX_EXAMPLES = 20
TRANSFORM_COLS = [f"transform_{k}" for k in "abcdef"]
_STRUCT8 = np.ones((3, 3), dtype=np.int32)


def parse_listing(kind: str, names: Iterable[str], cfg: BrightDataConfig) -> dict[tuple[str, str], str]:
    """Parse member names of archive ``kind`` into ``{(event, idx): member_name}``.

    Raises:
        DataIntegrityError: a name does not match the regex / has the wrong kind (<= 20 examples), a
            duplicate ``(event, idx)``, or an event outside ``cfg.event_types``.
    """
    rx = cfg.name_re
    out: dict[tuple[str, str], str] = {}
    failures: list[str] = []
    duplicates: list[str] = []
    unknown: set[str] = set()
    for name in names:
        m = rx.match(name)
        if m is None:
            failures.append(f"{kind}: {name} (regex)")
            continue
        if m.group("kind") != KINDS[kind]:
            failures.append(f"{kind}: {name} (kind {m.group('kind')} in {kind} archive)")
            continue
        key = (m.group("event"), m.group("idx"))
        if key[0] not in cfg.event_types:
            unknown.add(key[0])
        if key in out:
            duplicates.append(f"{kind}: {out[key]} / {name}")
        out[key] = name
    if failures:
        raise DataIntegrityError(
            f"{len(failures)} member name(s) in the {kind} archive do not match filename_regex; "
            f"examples: {failures[:MAX_EXAMPLES]}",
            context={"kind": kind, "n_failures": len(failures), "examples": failures[:MAX_EXAMPLES]},
        )
    if duplicates:
        raise DataIntegrityError(
            f"{len(duplicates)} duplicate (event, idx) member(s) in the {kind} archive: {duplicates[:MAX_EXAMPLES]}",
            context={"kind": kind, "examples": duplicates[:MAX_EXAMPLES]},
        )
    if unknown:
        raise DataIntegrityError(
            f"events {sorted(unknown)} in the {kind} archive are not in event_types (new data on the Hub: "
            "review the plan and the config before continuing)",
            context={"kind": kind, "unknown_events": sorted(unknown)},
        )
    return out


def build_triplets(
    listings: dict[str, dict[tuple[str, str], str]]
) -> tuple[dict[tuple[str, str], dict[str, str]], list[dict[str, Any]]]:
    """Group parsed listings of ``pre``/``post``/``target`` into complete triplets.

    Returns:
        ``(triplets, excluded)`` where ``triplets[(event, idx)] = {"pre": name, "post": name, "target": name}``
        and ``excluded`` rows have ``raw_id, event, idx, reason="incomplete_triplet", present``.
    """
    keys = set().union(*(set(v) for v in listings.values()))
    triplets: dict[tuple[str, str], dict[str, str]] = {}
    excluded: list[dict[str, Any]] = []
    for key in sorted(keys):
        present = {k: listings[k][key] for k in ("pre", "post", "target") if key in listings[k]}
        if len(present) == 3:
            triplets[key] = present
        else:
            excluded.append(
                {
                    "raw_id": f"{key[0]}_{key[1]}",
                    "event": key[0],
                    "idx": key[1],
                    "reason": "incomplete_triplet",
                    "present": ",".join(sorted(present)),
                }
            )
    return triplets, excluded


def mask_stats(data: bytes, name: str) -> dict[str, Any]:
    """Statistics of one mask GeoTIFF (single band, integer dtype).

    Returns:
        dict with ``member, h, w, crs_epsg, transform_a..f, bounds_minx..maxy, values (sorted list),
        px_counts (256 ints, only for uint8-range values), n_components``.

    Raises:
        DataIntegrityError: undecodable, more than one band or non-integer dtype.
    """
    from scipy import ndimage

    r = decode_geotiff(data, name)
    if r.count != 1:
        raise DataIntegrityError(f"{name}: mask must have 1 band, has {r.count}", context={"member": name})
    band = r.array[0]
    if not np.issubdtype(band.dtype, np.integer):
        raise DataIntegrityError(f"{name}: mask dtype {band.dtype} is not integer", context={"member": name})
    values = np.unique(band)
    in_range = band[(band >= 0) & (band <= 255)].astype(np.int64)
    counts = np.bincount(in_range.ravel(), minlength=256)[:256]
    _, n_comp = ndimage.label(band > 0, structure=_STRUCT8)
    rec: dict[str, Any] = {
        "member": name,
        "h": r.height,
        "w": r.width,
        "dtype": str(band.dtype),
        "crs_epsg": r.crs_epsg,
        "values": [int(v) for v in values],
        "px_counts": [int(c) for c in counts],
        "n_components": int(n_comp),
    }
    rec.update(dict(zip(TRANSFORM_COLS, r.transform)))
    rec.update(dict(zip(("bounds_minx", "bounds_miny", "bounds_maxx", "bounds_maxy"), r.bounds)))
    return rec


_WORKER_ZIP: zipfile.ZipFile | None = None


def _worker_init(path: str) -> None:
    global _WORKER_ZIP
    _WORKER_ZIP = zipfile.ZipFile(path, "r")


def _worker_task(name: str) -> dict[str, Any]:
    assert _WORKER_ZIP is not None
    try:
        return mask_stats(_WORKER_ZIP.read(name), name)
    except DmgcdError as exc:
        return {"member": name, "error": f"{type(exc).__name__}: {exc.message}"}
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        return {"member": name, "error": f"{type(exc).__name__}: {exc}"}


def analyze_targets(target_zip: Path, names: list[str], workers: int = 4) -> list[dict[str, Any]]:
    """Run :func:`mask_stats` on ``names`` of the local ``target_zip`` (``workers`` processes, spawn-safe).

    Raises:
        DataIntegrityError: any mask failed (all failures listed, <= 20 examples).
    """
    if workers <= 1:
        _worker_init(str(target_zip))
        try:
            results = [_worker_task(n) for n in names]
        finally:
            global _WORKER_ZIP
            if _WORKER_ZIP is not None:
                _WORKER_ZIP.close()
                _WORKER_ZIP = None
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers, initializer=_worker_init, initargs=(str(target_zip),)) as pool:
            results = pool.map(_worker_task, names, chunksize=16)
    errors = [f"{r['member']}: {r['error']}" for r in results if "error" in r]
    if errors:
        raise DataIntegrityError(
            f"{len(errors)} mask(s) failed analysis; examples: {errors[:MAX_EXAMPLES]}",
            context={"n_errors": len(errors), "examples": errors[:MAX_EXAMPLES]},
        )
    return results


def add_metric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``lon, lat, metric_epsg, bm_minx..bm_maxy, cx_m, cy_m, gsd_m`` (per-event metric CRS).

    Raises:
        DataIntegrityError: a footprint cannot be transformed (invalid georeferencing).
    """
    df = df.copy()
    lonlat = []
    for row in df.itertuples(index=False):
        b = (row.bounds_minx, row.bounds_miny, row.bounds_maxx, row.bounds_maxy)
        lonlat.append(bounds_center_lonlat(b, int(row.crs_epsg)))
    df["lon"] = [p[0] for p in lonlat]
    df["lat"] = [p[1] for p in lonlat]
    metric = {}
    for ev, sub in df.groupby("event", sort=True):
        metric[ev] = event_metric_epsg(sub["crs_epsg"].tolist(), list(zip(sub["lon"], sub["lat"])))
    df["metric_epsg"] = df["event"].map(metric).astype("int64")
    bm = []
    for row in df.itertuples(index=False):
        b = (row.bounds_minx, row.bounds_miny, row.bounds_maxx, row.bounds_maxy)
        try:
            bm.append(bounds_to_metric(b, int(row.crs_epsg), int(row.metric_epsg)))
        except ValueError as exc:
            raise DataIntegrityError(
                f"{row.raw_id}: cannot transform footprint to EPSG:{row.metric_epsg}: {exc}",
                context={"raw_id": row.raw_id},
            ) from exc
    for i, col in enumerate(("bm_minx", "bm_miny", "bm_maxx", "bm_maxy")):
        df[col] = [b[i] for b in bm]
    df["cx_m"] = (df["bm_minx"] + df["bm_maxx"]) / 2.0
    df["cy_m"] = (df["bm_miny"] + df["bm_maxy"]) / 2.0
    df["gsd_m"] = ((df["bm_maxx"] - df["bm_minx"]) / df["w"] + (df["bm_maxy"] - df["bm_miny"]) / df["h"]) / 2.0
    return df


def build_manifest(
    triplets: dict[tuple[str, str], dict[str, str]], stats: list[dict[str, Any]], cfg: BrightDataConfig
) -> pd.DataFrame:
    """Combine triplets and mask statistics into ``manifest_raw`` (sorted by event, idx).

    Raises:
        DataIntegrityError: mask values outside ``class_values`` (files and values listed).
    """
    by_member = {s["member"]: s for s in stats}
    allowed = set(cfg.class_values)
    bad: list[str] = []
    rows: list[dict[str, Any]] = []
    for (event, idx), members in sorted(triplets.items()):
        s = by_member[members["target"]]
        extra = sorted(set(s["values"]) - allowed)
        if extra:
            bad.append(f"{members['target']}: {extra}")
            continue
        row: dict[str, Any] = {
            "raw_id": f"{event}_{idx}",
            "event": event,
            "idx": idx,
            "event_type": cfg.event_types[event],
            "restricted": event in cfg.restricted_events,
            "member_pre": members["pre"],
            "member_post": members["post"],
            "member_target": members["target"],
            "crs_epsg": int(s["crs_epsg"]),
        }
        row.update({c: float(s[c]) for c in TRANSFORM_COLS})
        row.update({c: float(s[c]) for c in ("bounds_minx", "bounds_miny", "bounds_maxx", "bounds_maxy")})
        row.update(h=int(s["h"]), w=int(s["w"]))
        row.update({f"px_{v}": int(s["px_counts"][v]) for v in sorted(allowed)})
        row["n_components"] = int(s["n_components"])
        rows.append(row)
    if bad:
        raise DataIntegrityError(
            f"{len(bad)} mask(s) contain values outside class_values {sorted(allowed)}: {bad[:MAX_EXAMPLES]}",
            context={"n_files": len(bad), "examples": bad[:MAX_EXAMPLES]},
        )
    df = pd.DataFrame(rows)
    return add_metric_frame(df) if len(df) else df


def class_hist_by(df: pd.DataFrame, key: str, class_values: list[int]) -> pd.DataFrame:
    """Per-``key`` totals: ``n_images``, ``n_components``, ``px_<v>`` and class shares ``frac_<v>``."""
    px = [f"px_{v}" for v in class_values]
    g = df.groupby(key, sort=True)
    out = g[px + ["n_components"]].sum()
    out.insert(0, "n_images", g.size())
    tot = out[px].sum(axis=1).replace(0, np.nan)
    for v in class_values:
        out[f"frac_{v}"] = (out[f"px_{v}"] / tot).fillna(0.0)
    return out.reset_index()


def compare_with_expectations(df: pd.DataFrame, n_excluded: int, exp: BrightExpectations) -> list[str]:
    """Compare the inventory with ``configs/bright_expectations.yaml`` (the plan's verified facts).

    Returns:
        Human readable mismatches (empty list = consistent).
    """
    mismatches: list[str] = []
    counts = df.groupby("event").size().to_dict() if len(df) else {}
    if len(counts) != exp.n_events:
        mismatches.append(f"n_events: found {len(counts)}, expected {exp.n_events}")
    if len(df) != exp.n_triplets:
        mismatches.append(f"n_triplets: found {len(df)}, expected {exp.n_triplets}")
    if n_excluded:
        mismatches.append(f"{n_excluded} incomplete triplet(s); the facts say every triplet is complete")
    for ev, n_exp in sorted(exp.per_event_triplets.items()):
        n = int(counts.get(ev, 0))
        if n != n_exp:
            mismatches.append(f"{ev}: {n} triplets, expected {n_exp}")
    extra = sorted(set(counts) - set(exp.events))
    if extra:
        mismatches.append(f"events not in the expectations: {extra}")
    return mismatches


def default_expectations(cfg: BrightDataConfig) -> BrightExpectations | None:
    """``configs/bright_expectations.yaml`` when it exists and describes ``cfg.hf_repo``, else ``None``."""
    path = project_root() / "configs" / "bright_expectations.yaml"
    if not path.is_file():
        log.info("no expectations file at %s; inventory facts are not compared", path)
        return None
    exp = load_yaml_config(path, BrightExpectations)
    if exp.repo_id != cfg.hf_repo:
        log.info("expectations describe %s, config uses %s; facts are not compared", exp.repo_id, cfg.hf_repo)
        return None
    return exp


def run_inventory(
    cfg: BrightDataConfig, out_dir: Path, *, workers: int = 4, expectations: BrightExpectations | None = None
) -> dict[str, Any]:
    """Run the whole inventory and write its outputs; returns the report dict.

    Raises:
        DataIntegrityError: (status ``MISMATCH``) the counts differ from ``expectations`` — raised after
            all outputs and ``inventory_report.json`` have been written.
    """
    out_dir = Path(out_dir)
    with BrightSource(cfg) as src:
        listings = {k: parse_listing(k, src.member_names(k), cfg) for k in ("pre", "post", "target")}
        target_zip = src.target_path()
        traffic = src.traffic()
    triplets, excluded = build_triplets(listings)
    names = [m["target"] for _, m in sorted(triplets.items())]
    log.info("analysing %d masks from %s with %d worker(s)", len(names), target_zip, workers)
    stats = analyze_targets(target_zip, names, workers=workers)
    df = build_manifest(triplets, stats, cfg)
    missing_events = sorted(set(cfg.event_types) - set(df["event"]) if len(df) else set(cfg.event_types))
    if missing_events:
        log.warning("events configured in event_types but absent from the data: %s", missing_events)
    manifest_path = atomic_write_parquet(df, out_dir / "manifest_raw.parquet")
    excl_df = pd.DataFrame(excluded, columns=["raw_id", "event", "idx", "reason", "present"])
    atomic_write_csv(excl_df, out_dir / "excluded.csv")
    hist = class_hist_by(df, "event", cfg.class_values)
    atomic_write_csv(hist, out_dir / "class_hist_event.csv")
    per_event = {
        ev: {
            "n_images": int(len(sub)),
            "n_components": int(sub["n_components"].sum()),
            "crs_epsg": sorted(int(e) for e in sub["crs_epsg"].unique()),
            "metric_epsg": int(sub["metric_epsg"].iloc[0]),
            "gsd_m_median": float(sub["gsd_m"].median()),
        }
        for ev, sub in df.groupby("event", sort=True)
    }
    mask_shapes = dict(Counter(f"{s['h']}x{s['w']}" for s in stats))
    mask_dtypes = dict(Counter(str(s["dtype"]) for s in stats))
    mismatches = compare_with_expectations(df, len(excl_df), expectations) if expectations is not None else []
    report = {
        "status": "OK",
        "hf_repo": cfg.hf_repo,
        "hf_revision": cfg.hf_revision,
        "n_triplets": int(len(df)),
        "n_excluded": int(len(excl_df)),
        "n_events": int(df["event"].nunique()) if len(df) else 0,
        "per_event": per_event,
        "missing_events": missing_events,
        "mask_shapes": mask_shapes,
        "mask_dtypes": mask_dtypes,
        "expectations": None if expectations is None else {"repo_id": expectations.repo_id, "mismatches": mismatches},
        "manifest_raw_sha256": sha256_file(manifest_path),
        "target_zip": str(target_zip),
        "target_zip_sha256": sha256_file(target_zip),
        "traffic": traffic,
    }
    if mismatches:
        report["status"] = "MISMATCH"
    atomic_write_json(out_dir / "inventory_report.json", report)
    if mismatches:
        raise DataIntegrityError(
            f"inventory differs from the expected BRIGHT facts: {mismatches[:MAX_EXAMPLES]}",
            context={"mismatches": mismatches},
            status="MISMATCH",
        )
    return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.inventory", description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="meta directory (outputs + report.json)")
    p.add_argument("--workers", type=int, default=min(4, cpu_count_effective()))
    p.add_argument(
        "--expectations", type=Path, default=None,
        help="facts YAML to compare against (default: configs/bright_expectations.yaml when it matches hf_repo)",
    )
    p.add_argument("--no-expectations", action="store_true", help="skip the comparison with the expected facts")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    cfg = load_bright_config(args.config)
    if args.no_expectations:
        exp = None
    elif args.expectations is not None:
        exp = load_yaml_config(args.expectations, BrightExpectations)
    else:
        exp = default_expectations(cfg)
    report = run_inventory(cfg, args.out, workers=max(1, args.workers), expectations=exp)
    summary = [
        f"inventory: {report['n_triplets']} triplets, {report['n_events']} events, "
        f"{report['n_excluded']} excluded -> {Path(args.out) / 'manifest_raw.parquet'}",
        *[
            f"  {ev:20s} {e['n_images']:5d} img {e['n_components']:7d} comp EPSG{e['crs_epsg']} -> {e['metric_epsg']}"
            for ev, e in report["per_event"].items()
        ],
    ]
    return CliResult(status="OK", details={k: v for k, v in report.items() if k != "per_event"}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
