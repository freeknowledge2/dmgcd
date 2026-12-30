"""Prepare BRIGHT R-core (original 1024 x 1024 GeoTIFFs) for DMGCD 2.0 on a Kaggle CPU session (P02-2). No GPU.

Two stages, so the owner sees sizes and counts before anything large is transferred:

``--plan``    reads only the archives' central directories (pre/post over HTTP Range, ``target.zip`` 48 MB downloaded)
              and the 11 R-core event lists; writes ``plan.json``: members per event and kind, compressed and
              uncompressed sizes, completeness of (pre, post, target) triplets, required workspace, free space.
``--extract`` copies ONLY R-core members, byte for byte (original GeoTIFF bytes, zip CRC checked), into the official
              layout ``<out>/{pre-event,post-event,target}/``; R-ext members (research_ok: restricted) are never read.
              Every triplet is decoded and validated (uint8 images, pre >= 3 bands, post 1 band, mask values in
              {0,1,2,3,255}, identical shape, CRS and geotransform across pre/post/target), class pixels and 4-connected
              GT components are counted, an 8x8 average hash of every pre image is computed for cross-event
              near-duplicate checks and the per-event footprint (EPSG:4326) for geographic overlap checks. Writes
              ``DATASET_MANIFEST.json`` (deterministic, sha256 of every file), ``composition.csv`` (input of the fold
              draw), ``prepare_report.json`` (volatile facts: times, traffic) and the report via ``@cli_entry``.

Source pinned in ``configs/data_bright.yaml`` (``hf_repo`` Kullervo/BRIGHT, ``hf_revision`` 46f202d9...). Output belongs
in the session output (private notebook output), never in a public Kaggle Dataset (BRIGHT optics are CC BY-NC 4.0 or
of unknown licence per event, see ``configs/data_registry.yaml``).

``python tools/research_v2/prepare_bright_v2.py --plan --out /kaggle/working/bright_plan``
``python tools/research_v2/prepare_bright_v2.py --extract --out /kaggle/working/bright_v2 [--budget-gb 15]``
``python tools/research_v2/prepare_bright_v2.py --extract --local-zip-dir <dir> --out <dir>`` (archives already local)
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import os
import sys
import zipfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from dmgcd.data.bright_source import BrightSource, decode_geotiff, load_bright_config
from dmgcd.disk import free_gb, require_free_gb
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.folds_v2 import R_CORE
from dmgcd.io_utils import atomic_write_bytes, atomic_write_json, atomic_write_text
from dmgcd.licenses import load_registry
from dmgcd.metrics_v2 import component_counts
from dmgcd.platform_utils import project_root
from dmgcd.v2.manifest import write_manifest
from dmgcd.v2.packed import LAYOUT_DIRS, pack_path
from dmgcd.v2.packed import read_bytes as read_packed

KINDS = {"pre": ("pre-event", "_pre_disaster.tif"), "post": ("post-event", "_post_disaster.tif"),
         "target": ("target", "_building_damage.tif")}
HAZARD = {"bata-explosion": "explosion", "beirut-explosion": "explosion", "congo-volcano": "volcano",
          "haiti-earthquake": "earthquake", "hawaii-wildfire": "wildfire", "la_palma-volcano": "volcano",
          "libya-flood": "flood", "marshall-wildfire": "wildfire", "morocco-earthquake": "earthquake",
          "noto-earthquake": "earthquake", "turkey-earthquake": "earthquake"}
LOW_INFO_STD = 8.0  # thumbnail std (0..255) below which a pre image is treated as low-information
NEAR_DUP_MAD = 4.0  # mean abs. difference (0..255) of 32x32 thumbnails below which an aHash collision is a near-duplicate
TRANSFORM_TOL_PX = 0.01  # pre/post/target geotransforms must agree to 1 % of a pixel


def _index(src: BrightSource, name_re: Any) -> dict[str, dict[str, str]]:
    """``{tile_id: {kind: member}}`` over all three archives (all events; filtering happens later)."""
    out: dict[str, dict[str, str]] = {}
    for kind in KINDS:
        for m in src.member_names(kind):
            g = name_re.match(m)
            if g is None:
                continue
            tid = f"{g.group('event')}_{g.group('idx')}"
            out.setdefault(tid, {})[kind] = m
    return out


def _licences() -> dict[str, Any]:
    reg = load_registry()
    out = {}
    for ev in R_CORE:
        e = reg.get(f"bright:{ev}")
        out[ev] = {"registry_id": e.id, "license_ids": list(e.license_ids), "research_ok": e.research_ok,
                   "commercial_ok": e.commercial_ok, "hazard": HAZARD[ev]}
    return out


def plan(src: BrightSource, name_re: Any, out: Path) -> dict[str, Any]:
    """Sizes and completeness from the central directories only."""
    idx = _index(src, name_re)
    events: dict[str, Any] = {}
    incomplete = []
    for tid, kinds in sorted(idx.items()):
        ev = tid.rsplit("_", 1)[0]
        if ev not in R_CORE:
            continue
        if set(kinds) != set(KINDS):
            incomplete.append({"tile_id": tid, "has": sorted(kinds)})
            continue
        e = events.setdefault(ev, {"n_triplets": 0, **{f"{k}_compressed": 0 for k in KINDS}, **{f"{k}_uncompressed": 0 for k in KINDS}})
        e["n_triplets"] += 1
        for k, m in kinds.items():
            info = src.member_info(k, m)
            e[f"{k}_compressed"] += info.compress_size
            e[f"{k}_uncompressed"] += info.file_size
    all_events = sorted({t.rsplit("_", 1)[0] for t in idx})
    unc = sum(v[f"{k}_uncompressed"] for v in events.values() for k in KINDS)
    res = {"events_in_archives": all_events, "r_core_events_found": sorted(events), "missing_r_core": sorted(set(R_CORE) - set(events)),
           "per_event": events, "n_triplets_r_core": sum(v["n_triplets"] for v in events.values()), "incomplete_r_core": incomplete,
           "bytes_uncompressed_r_core": unc, "bytes_compressed_r_core": sum(v[f"{k}_compressed"] for v in events.values() for k in KINDS),
           "workspace_needed_gb": round(unc * 1.10 / 1e9 + 0.1, 3), "free_gb_out": round(free_gb(out), 2),
           # --pack zip stores the same member bytes deflated: roughly the archives' compressed size (+15 % margin, our
           # deflate level may differ from upstream's)
           "workspace_needed_gb_packed": round(sum(v[f"{k}_compressed"] for v in events.values() for k in KINDS) * 1.15 / 1e9 + 0.1, 3),
           "licences": _licences(), "traffic": src.traffic()}
    atomic_write_json(out / "plan.json", res)
    return res


def _ahash(img: np.ndarray) -> str:
    """64-bit average hash of the luminance of an (H, W, C>=3) uint8 image, as 16 hex digits."""
    g = img[..., :3].astype(np.float32).mean(axis=2)
    h, w = g.shape
    small = g[: h - h % 8, : w - w % 8].reshape(8, (h - h % 8) // 8, 8, (w - w % 8) // 8).mean(axis=(1, 3))
    bits = (small > small.mean()).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def _thumb(img: np.ndarray, n: int = 32) -> np.ndarray:
    """n x n block-mean luminance thumbnail (uint8) of an (H, W, C>=3) image; used to confirm aHash collisions."""
    g = img[..., :3].astype(np.float32).mean(axis=2)
    h, w = g.shape
    g = g[: h - h % n, : w - w % n]
    return g.reshape(n, g.shape[0] // n, n, g.shape[1] // n).mean(axis=(1, 3)).round().astype(np.uint8)


def _confirmed_near_duplicates(recs: list[dict[str, Any]], thumbs: dict[str, np.ndarray]) -> list[list[Any]]:
    """Pairs of tiles from DIFFERENT events with equal aHash and thumbnail MAD <= NEAR_DUP_MAD (sorted).

    Near-uniform thumbnails (std < LOW_INFO_STD, e.g. mostly no-data padding or open water) carry no scene content and
    would match each other across events without being duplicates; they are excluded here and counted separately
    (``low_information_tiles`` in the manifest validation)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        groups.setdefault(r["pre_ahash"], []).append(r)
    out = []
    for g in groups.values():
        for a, b in itertools.combinations(sorted(g, key=lambda r: r["tile_id"]), 2):
            if a["event"] != b["event"] and min(thumbs[a["tile_id"]].std(), thumbs[b["tile_id"]].std()) >= LOW_INFO_STD:
                mad = float(np.abs(thumbs[a["tile_id"]].astype(np.int16) - thumbs[b["tile_id"]].astype(np.int16)).mean())
                if mad <= NEAR_DUP_MAD:
                    out.append([a["tile_id"], b["tile_id"], round(mad, 3)])
    return sorted(out)


def _validate(tid: str, rasters: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    pre, post, tgt = rasters["pre"], rasters["post"], rasters["target"]
    problems: list[str] = []
    if pre.dtype != "uint8" or post.dtype != "uint8":
        problems.append(f"dtype pre {pre.dtype} post {post.dtype} (uint8 expected)")
    if pre.count < 3:
        problems.append(f"pre has {pre.count} bands (>= 3 expected)")
    if post.count != 1:
        problems.append(f"post has {post.count} bands (1 expected)")
    shapes = {(r.height, r.width) for r in (pre, post, tgt)}
    if len(shapes) != 1:
        problems.append(f"shapes differ {sorted(shapes)}")
    if len({r.crs_epsg for r in (pre, post, tgt)}) != 1:
        problems.append(f"CRS differ pre {pre.crs_epsg} post {post.crs_epsg} target {tgt.crs_epsg}")
    tdiff = max(abs(a - b) for r in (post, tgt) for a, b in zip(pre.transform, r.transform))
    if tdiff > TRANSFORM_TOL_PX * abs(pre.transform[0]):
        problems.append(f"geotransforms differ by {tdiff:.3g} CRS units (> {TRANSFORM_TOL_PX} px): pre {pre.transform} "
                        f"post {post.transform} target {tgt.transform}")
    mask = tgt.array[0]
    vals, counts = np.unique(mask, return_counts=True)
    bad = [int(v) for v in vals if int(v) not in (0, 1, 2, 3, 255)]
    if bad:
        problems.append(f"mask values {bad[:10]} outside {{0,1,2,3,255}}")
    px = {int(v): int(c) for v, c in zip(vals, counts)}
    comp = component_counts(np.where(np.isin(mask, (0, 1, 2, 3, 255)), mask, 255).astype(np.uint8)) if not bad else {1: 0, 2: 0, 3: 0}
    img = np.moveaxis(pre.array, 0, -1)
    rec = {"tile_id": tid, "event": tid.rsplit("_", 1)[0], "crs_epsg": pre.crs_epsg, "pixel_size": [abs(pre.transform[0]), abs(pre.transform[4])],
           "shape": [pre.height, pre.width], "bounds": list(pre.bounds), "max_transform_diff": tdiff,
           "px": {str(k): px.get(k, 0) for k in (0, 1, 2, 3, 255)}, "components": {str(k): int(comp[k]) for k in (1, 2, 3)},
           "pre_range": [int(img[..., :3].min()), int(img[..., :3].max())], "post_range": [int(post.array.min()), int(post.array.max())],
           "pre_ahash": _ahash(img)}
    return rec, problems


def _footprint_4326(recs: list[dict[str, Any]]) -> list[float]:
    from rasterio.warp import transform_bounds

    boxes = [transform_bounds(f"EPSG:{r['crs_epsg']}", "EPSG:4326", *r["bounds"]) for r in recs]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _overlap(a: list[float], b: list[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def extract(src: BrightSource, name_re: Any, out: Path, cfg_meta: dict[str, Any], budget_gb: float, pack: str = "none") -> dict[str, Any]:
    """Copy, validate and describe all R-core triplets; returns the summary.

    ``pack="zip"`` stores each layout folder as ``<folder>.zip`` (deflate, original member bytes, fixed timestamps)
    instead of loose files; the manifest is identical either way (``dmgcd.v2.packed``).
    """
    idx = _index(src, name_re)
    tids = sorted(t for t, k in idx.items() if t.rsplit("_", 1)[0] in R_CORE)
    missing = sorted(set(R_CORE) - {t.rsplit("_", 1)[0] for t in tids})
    if missing:
        raise DataIntegrityError(f"R-core events {missing} not found in the archives", context={"missing": missing})
    incomplete = [t for t in tids if set(idx[t]) != set(KINDS)]
    if incomplete:
        raise DataIntegrityError(f"{len(incomplete)} R-core tiles lack pre/post/target, e.g. {incomplete[:5]}", context={"examples": incomplete[:20]})
    if pack not in ("none", "zip"):
        raise DataIntegrityError(f"pack={pack!r}; expected 'none' or 'zip'", context={})
    size = (lambda i: i.compress_size * 1.15) if pack == "zip" else (lambda i: i.file_size)
    need = sum(size(src.member_info(k, idx[t][k])) for t in tids for k in KINDS) / 1e9
    if need > budget_gb:
        raise DataIntegrityError(f"R-core needs {need:.2f} GB (pack={pack}) > budget {budget_gb} GB", context={"need_gb": need})
    require_free_gb(out, need * 1.05)
    if pack == "none":
        for sub, _ in KINDS.values():
            (out / sub).mkdir(parents=True, exist_ok=True)
    recs: list[dict[str, Any]] = []
    problems: dict[str, list[str]] = {}
    thumbs: dict[str, np.ndarray] = {}
    t0 = time.time()
    for kind in ("target", "pre", "post"):                      # archive-offset order inside each archive
        sub, suffix = KINDS[kind]
        names = {idx[t][kind]: t for t in tids}
        if pack == "zip":
            final = pack_path(out, sub)
            tmp = final.with_suffix(".zip.tmp")
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for member, data in src.iter_members_offset_order(kind, list(names)):
                    zi = zipfile.ZipInfo(f"{names[member]}{suffix}", date_time=(1980, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(zi, data, compresslevel=6)
            os.replace(tmp, final)
        else:
            for member, data in src.iter_members_offset_order(kind, list(names)):
                atomic_write_bytes(out / sub / f"{names[member]}{suffix}", data)
    for i, tid in enumerate(tids):
        rasters = {k: decode_geotiff(read_packed(out, f"{KINDS[k][0]}/{tid}{KINDS[k][1]}"), f"{tid}:{k}") for k in KINDS}
        rec, prob = _validate(tid, rasters)
        thumbs[tid] = _thumb(np.moveaxis(rasters["pre"].array, 0, -1))
        recs.append(rec)
        if prob:
            problems[tid] = prob
        if i % 200 == 0:
            print(f"validated {i}/{len(tids)} ({time.time() - t0:.0f} s)", flush=True)
    by_ev: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_ev.setdefault(r["event"], []).append(r)
    events = _licences()
    for ev, rs in by_ev.items():
        events[ev].update({"n_tiles": len(rs), "crs_epsg": sorted({r["crs_epsg"] for r in rs}),
                           "pixel_size_range": [min(r["pixel_size"][0] for r in rs), max(r["pixel_size"][0] for r in rs)],
                           "footprint_4326": _footprint_4326(rs),
                           "px": {k: sum(r["px"][k] for r in rs) for k in ("0", "1", "2", "3", "255")},
                           "components": {k: sum(r["components"][k] for r in rs) for k in ("1", "2", "3")}})
    geo_overlaps = [[a, b] for a, b in itertools.combinations(sorted(by_ev), 2)
                    if _overlap(events[a]["footprint_4326"], events[b]["footprint_4326"])]
    hashes: dict[str, set[str]] = {}
    for r in recs:
        hashes.setdefault(r["pre_ahash"], set()).add(r["event"])
    cross_event_dups = sorted([h, sorted(evs)] for h, evs in hashes.items() if len(evs) > 1)
    within = {h: [r["tile_id"] for r in recs if r["pre_ahash"] == h] for h, evs in hashes.items()}
    within_dups = sorted(v for v in within.values() if len(v) > 1)
    validation = {"n_tiles": len(recs), "n_problem_tiles": len(problems), "problems": problems,
                  "geo_overlapping_event_pairs": geo_overlaps, "cross_event_ahash_collisions": cross_event_dups,
                  "cross_event_near_duplicates": _confirmed_near_duplicates(recs, thumbs), "near_duplicate_mad_threshold": NEAR_DUP_MAD,
                  "low_information_tiles": sorted(t for t, th in thumbs.items() if th.std() < LOW_INFO_STD),
                  "within_dataset_ahash_groups": within_dups[:200], "n_within_dataset_ahash_groups": len(within_dups)}
    source = {"hf_repo": cfg_meta["hf_repo"], "hf_revision": cfg_meta["hf_revision"], "archives": cfg_meta["zips"],
              "events": list(R_CORE), "excluded_events_never_read": sorted({t.rsplit("_", 1)[0] for t in idx} - set(R_CORE)),
              "restricted_events_in_config": cfg_meta["restricted_events"],
              "members": {t: idx[t] for t in tids}}
    mpath, msha = write_manifest(out, source=source, events=events, tiles=recs, validation=validation)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["event", "hazard", "n_tiles", "n_comp_damaged", "n_comp_destroyed", "source"])
    for ev in sorted(by_ev):
        w.writerow([ev, HAZARD[ev], events[ev]["n_tiles"], events[ev]["components"]["2"], events[ev]["components"]["3"],
                    f"DATASET_MANIFEST.json sha256 {msha}"])
    atomic_write_text(out / "composition.csv", buf.getvalue())
    if problems:
        raise DataIntegrityError(f"{len(problems)} tiles failed validation (see DATASET_MANIFEST.json validation.problems)",
                                 context={"examples": dict(list(problems.items())[:5]), "manifest_sha256": msha})
    stored = sum(f.stat().st_size for f in out.rglob("*.tif")) + sum(pack_path(out, d).stat().st_size for d in LAYOUT_DIRS
                                                                     if pack_path(out, d).is_file())
    return {"manifest": str(mpath), "manifest_sha256": msha, "pack": pack, "stored_bytes": stored, "n_tiles": len(recs), "events": {e: events[e]["n_tiles"] for e in sorted(by_ev)},
            "geo_overlaps": geo_overlaps, "cross_event_dups": len(cross_event_dups), "seconds": round(time.time() - t0, 1)}


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--extract", action="store_true")
    ap.add_argument("--config", type=Path, default=project_root() / "configs" / "data_bright.yaml")
    ap.add_argument("--local-zip-dir", type=Path, default=None, help="use local archives instead of HTTP Range streaming")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/bright_work"), help="where target.zip is downloaded")
    ap.add_argument("--budget-gb", type=float, default=15.0)
    ap.add_argument("--pack", choices=("none", "zip"), default="none",
                    help="zip: store each layout folder as <folder>.zip (Kaggle, where R-core unpacked exceeds the disk budget)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="prepare_bright_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Plan or extract BRIGHT R-core."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    cfg = load_bright_config(a.config)
    cfg.work_dir = a.work_dir
    if a.local_zip_dir is not None:
        cfg.source_mode, cfg.local_zip_dir = "local", a.local_zip_dir
    a.out.mkdir(parents=True, exist_ok=True)
    mism = {e: (h, cfg.event_types.get(e)) for e, h in HAZARD.items() if cfg.event_types.get(e) != h}
    if mism:
        raise DataIntegrityError(f"hazard of R-core events differs from {a.config}: {mism}", context={"mismatch": mism})
    meta = {"hf_repo": cfg.hf_repo, "hf_revision": cfg.hf_revision, "zips": {k: cfg.zips.get(k) for k in KINDS},
            "restricted_events": list(cfg.restricted_events)}
    with BrightSource(cfg) as src:
        if a.plan:
            res = plan(src, cfg.name_re, a.out)
            return CliResult(status="PLAN", details={k: res[k] for k in ("n_triplets_r_core", "bytes_uncompressed_r_core", "workspace_needed_gb",
                                                                         "free_gb_out", "missing_r_core")},
                             summary=[f"R-core triplets {res['n_triplets_r_core']}, {res['bytes_uncompressed_r_core'] / 1e9:.2f} GB uncompressed, "
                                      f"need {res['workspace_needed_gb']} GB, free {res['free_gb_out']} GB"])
        res = extract(src, cfg.name_re, a.out, meta, a.budget_gb, a.pack)
        atomic_write_json(a.out / "prepare_report.json", {**res, "traffic": src.traffic()})
    return CliResult(status="OK", details=res, summary=[f"{res['n_tiles']} R-core tiles, manifest sha256 {res['manifest_sha256']}"])


if __name__ == "__main__":
    raise SystemExit(main())
