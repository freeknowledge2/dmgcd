"""Nine zero-leak assertions over BRIGHT splits and tiles; each raises DataLeakError with <= 20 examples.

``python -m dmgcd.data.check_splits --meta <meta> --tiles <tiles_dir>``

1. raw_id disjoint between splits.
2. group_id disjoint between splits.
3. ood_test events disjoint from train / val_iid / test_iid events.
4. ood_ext events disjoint from all other used splits, and no ood_ext tile in the main manifest.
5. No footprint overlap of val_iid / test_iid tiles with train tiles (same event, metric CRS).
6. Every val_iid / test_iid image is at least ``buffer_m`` from every train image of its event.
7. No duplicated content: each non-constant ``md5_pre_array`` / ``md5_post_array`` occurs in <= 1 split.
8. The split of every tile equals the split of its raw_id (split made before tiling).
9. sha256 of manifest_raw equals ``splits_bright.yaml``; tile mask values within {class_values, 255}.

``discard`` rows are never used for training/evaluation and are ignored by assertions 1-3.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from dmgcd.data.splits import IID_SPLITS, USED_SPLITS
from dmgcd.data.tables import read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, DataLeakError, cli_entry
from dmgcd.io_utils import sha256_file
from dmgcd.logging_utils import setup_logging

__all__ = [
    "MAX_EXAMPLES",
    "assert_raw_ids_disjoint",
    "assert_groups_disjoint",
    "assert_ood_test_isolated",
    "assert_ood_ext_isolated",
    "assert_no_tile_overlap",
    "assert_buffer",
    "assert_no_duplicate_content",
    "assert_tile_split_matches_raw",
    "assert_manifest_hash_and_mask_values",
    "LeakCheckInputs",
    "load_inputs",
    "run_all_checks",
    "main",
]

log = logging.getLogger(__name__)

MAX_EXAMPLES = 20


def _fail(n: int, name: str, examples: list[Any]) -> None:
    raise DataLeakError(
        f"[{n}] {name}: {len(examples)} violation(s); examples: {examples[:MAX_EXAMPLES]}",
        context={"assertion": n, "name": name, "n_violations": len(examples), "examples": examples[:MAX_EXAMPLES]},
    )


def _used(splits: pd.DataFrame) -> pd.DataFrame:
    return splits[splits["split"].isin(USED_SPLITS)]


def assert_raw_ids_disjoint(splits: pd.DataFrame) -> None:
    """[1] every raw_id belongs to exactly one used split."""
    u = _used(splits)
    n = u.groupby("raw_id")["split"].nunique()
    dup_rows = u[u.duplicated("raw_id", keep=False)]["raw_id"].unique().tolist()
    bad = sorted(set(n[n > 1].index.tolist()) | set(dup_rows))
    if bad:
        _fail(1, "raw_id in more than one split row", bad)


def assert_groups_disjoint(splits: pd.DataFrame) -> None:
    """[2] every group_id belongs to exactly one used split."""
    u = _used(splits)
    n = u.groupby("group_id")["split"].agg(lambda s: sorted(set(s)))
    bad = [f"{g}: {s}" for g, s in n.items() if len(s) > 1]
    if bad:
        _fail(2, "group_id shared by splits", bad)


def _events(splits: pd.DataFrame, names: tuple[str, ...] | list[str]) -> set[str]:
    return set(splits.loc[splits["split"].isin(names), "event"])


def assert_ood_test_isolated(splits: pd.DataFrame) -> None:
    """[3] ood_test events never appear in train / val_iid / test_iid."""
    bad = sorted(_events(splits, ["ood_test"]) & _events(splits, list(IID_SPLITS)))
    if bad:
        _fail(3, "ood_test events also in IID splits", bad)


def assert_ood_ext_isolated(splits: pd.DataFrame, tiles: pd.DataFrame) -> None:
    """[4] ood_ext events disjoint from every other used split; no ood_ext tile in the main manifest."""
    others = [s for s in USED_SPLITS if s != "ood_ext"]
    bad: list[str] = [f"event {e}" for e in sorted(_events(splits, ["ood_ext"]) & _events(splits, others))]
    ext_events = _events(splits, ["ood_ext"])
    if len(tiles):
        bad += [f"tile {t}" for t in tiles.loc[tiles["split"] == "ood_ext", "tile_id"].tolist()]
        bad += [f"tile {t} (event {e})" for t, e in tiles.loc[tiles["event"].isin(ext_events), ["tile_id", "event"]].itertuples(index=False)]
    if bad:
        _fail(4, "ood_ext leaked", bad)


def assert_no_tile_overlap(tiles: pd.DataFrame) -> None:
    """[5] val_iid / test_iid tile footprints do not overlap train tiles (same event and metric CRS)."""
    import shapely
    from shapely import STRtree

    bad: list[str] = []
    if not len(tiles):
        return
    for (ev, epsg), sub in tiles.groupby(["event", "metric_epsg"], sort=True):
        tr = sub[sub["split"] == "train"]
        ev_t = sub[sub["split"].isin(("val_iid", "test_iid"))]
        if tr.empty or ev_t.empty:
            continue
        tb = shapely.box(tr["tb_minx"].to_numpy(), tr["tb_miny"].to_numpy(), tr["tb_maxx"].to_numpy(), tr["tb_maxy"].to_numpy())
        eb = shapely.box(ev_t["tb_minx"].to_numpy(), ev_t["tb_miny"].to_numpy(), ev_t["tb_maxx"].to_numpy(), ev_t["tb_maxy"].to_numpy())
        tree = STRtree(tb)
        qi, ti = tree.query(eb, predicate="intersects")
        for i, j in zip(qi.tolist(), ti.tolist()):
            if float(shapely.area(shapely.intersection(eb[i], tb[j]))) > 0.0:
                bad.append(f"{ev_t['tile_id'].iloc[i]} overlaps train {tr['tile_id'].iloc[j]}")
    if bad:
        _fail(5, "val/test tiles overlap train tiles", bad)


def assert_buffer(splits: pd.DataFrame, manifest: pd.DataFrame, buffer_m: float) -> None:
    """[6] every val_iid / test_iid image is >= ``buffer_m`` from every train image of the same event."""
    import shapely
    from shapely import STRtree

    df = splits[["raw_id", "split"]].merge(manifest[["raw_id", "event", "bm_minx", "bm_miny", "bm_maxx", "bm_maxy"]], on="raw_id")
    bad: list[str] = []
    for ev, sub in df.groupby("event", sort=True):
        tr = sub[sub["split"] == "train"]
        ev_t = sub[sub["split"].isin(("val_iid", "test_iid"))]
        if tr.empty or ev_t.empty:
            continue
        tb = shapely.box(tr["bm_minx"].to_numpy(), tr["bm_miny"].to_numpy(), tr["bm_maxx"].to_numpy(), tr["bm_maxy"].to_numpy())
        eb = shapely.box(ev_t["bm_minx"].to_numpy(), ev_t["bm_miny"].to_numpy(), ev_t["bm_maxx"].to_numpy(), ev_t["bm_maxy"].to_numpy())
        idx, d = STRtree(tb).query_nearest(eb, return_distance=True, all_matches=False)
        for i, j, dist in zip(idx[0].tolist(), idx[1].tolist(), np.asarray(d).tolist()):
            if dist < buffer_m:
                bad.append(f"{ev_t['raw_id'].iloc[i]} is {dist:.1f} m from train {tr['raw_id'].iloc[j]} (< {buffer_m} m)")
    if bad:
        _fail(6, "buffer violated", bad)


def assert_no_duplicate_content(tiles: pd.DataFrame) -> None:
    """[7] each non-constant pre/post array hash occurs in at most one split (constant arrays carry no content)."""
    bad: list[str] = []
    if not len(tiles):
        return
    for col, const_col in (("md5_pre_array", "pre_is_constant"), ("md5_post_array", "post_is_constant")):
        sub = tiles[~tiles[const_col].astype(bool)]
        n = sub.groupby(col)["split"].agg(lambda s: sorted(set(s)))
        bad += [f"{col} {h[:12]}: {s}" for h, s in n.items() if len(s) > 1]
    if bad:
        _fail(7, "identical tile content in several splits", bad)


def assert_tile_split_matches_raw(tiles: pd.DataFrame, splits: pd.DataFrame) -> None:
    """[8] tile split == split of its raw_id; every tile's raw_id exists in the split table."""
    if not len(tiles):
        return
    m = tiles[["tile_id", "raw_id", "split"]].merge(splits[["raw_id", "split"]], on="raw_id", how="left", suffixes=("", "_raw"))
    bad = [f"{r.tile_id}: tile {r.split} != raw {r.split_raw}" for r in m.itertuples(index=False) if r.split != r.split_raw]
    if bad:
        _fail(8, "tile split differs from raw split", bad)


def assert_manifest_hash_and_mask_values(
    manifest_path: Path, splits_doc: dict[str, Any], tiles: pd.DataFrame, allowed_values: set[int]
) -> None:
    """[9] manifest_raw sha256 matches splits_bright.yaml; mask values in tiles within ``allowed_values``."""
    bad: list[str] = []
    actual = sha256_file(manifest_path)
    expected = splits_doc.get("manifest_raw_sha256")
    if actual != expected:
        bad.append(f"manifest_raw sha256 {actual} != splits_bright.yaml {expected}")
    if len(tiles):
        for tid, vals in tiles[["tile_id", "mask_values"]].itertuples(index=False):
            got = {int(v) for v in str(vals).split(",") if v != ""}
            extra = sorted(got - allowed_values)
            if extra:
                bad.append(f"{tid}: mask values {extra}")
    if bad:
        _fail(9, "manifest hash / mask values", bad)


class LeakCheckInputs:
    """Loaded tables for :func:`run_all_checks`."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        manifest_path: Path,
        splits: pd.DataFrame,
        splits_doc: dict[str, Any],
        tiles: pd.DataFrame,
    ) -> None:
        self.manifest = manifest
        self.manifest_path = manifest_path
        self.splits = splits
        self.splits_doc = splits_doc
        self.tiles = tiles


def load_inputs(meta: Path, tiles_dir: Path | None) -> LeakCheckInputs:
    """Load ``manifest_raw.parquet``, ``splits.parquet``, ``splits_bright.yaml`` and the tile manifest.

    Raises:
        DataIntegrityError: a required file is missing.
    """
    meta = Path(meta)
    need = [meta / "manifest_raw.parquet", meta / "splits.parquet", meta / "splits_bright.yaml"]
    if tiles_dir is not None:
        need.append(Path(tiles_dir) / "manifest_tiles.parquet")
    missing = [str(p) for p in need if not p.is_file()]
    if missing:
        raise DataIntegrityError(f"leak check inputs missing: {missing}", context={"missing": missing})
    with open(meta / "splits_bright.yaml", "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    tiles = read_parquet(Path(tiles_dir) / "manifest_tiles.parquet") if tiles_dir is not None else pd.DataFrame()
    return LeakCheckInputs(read_parquet(need[0]), need[0], read_parquet(need[1]), doc, tiles)


def run_all_checks(inp: LeakCheckInputs, class_values: list[int] | None = None) -> list[dict[str, Any]]:
    """Run the nine assertions; returns per-assertion results and raises DataLeakError if any failed."""
    cfg = inp.splits_doc.get("split_config", {})
    buffer_m = float(cfg.get("buffer_m", 0.0))
    allowed = set(class_values if class_values is not None else cfg.get("class_values", [0, 1, 2, 3])) | {255}
    checks: list[tuple[int, str, Callable[[], None]]] = [
        (1, "raw_id disjoint", lambda: assert_raw_ids_disjoint(inp.splits)),
        (2, "group_id disjoint", lambda: assert_groups_disjoint(inp.splits)),
        (3, "ood_test isolated", lambda: assert_ood_test_isolated(inp.splits)),
        (4, "ood_ext isolated", lambda: assert_ood_ext_isolated(inp.splits, inp.tiles)),
        (5, "no val/test-train tile overlap", lambda: assert_no_tile_overlap(inp.tiles)),
        (6, f"buffer >= {buffer_m} m", lambda: assert_buffer(inp.splits, inp.manifest, buffer_m)),
        (7, "no duplicated content", lambda: assert_no_duplicate_content(inp.tiles)),
        (8, "tile split == raw split", lambda: assert_tile_split_matches_raw(inp.tiles, inp.splits)),
        (9, "manifest hash + mask values", lambda: assert_manifest_hash_and_mask_values(inp.manifest_path, inp.splits_doc, inp.tiles, allowed)),
    ]
    results: list[dict[str, Any]] = []
    failures: list[DataLeakError] = []
    for n, name, fn in checks:
        try:
            fn()
            results.append({"assertion": n, "name": name, "status": "PASS"})
        except DataLeakError as exc:
            log.error("%s", exc.message)
            results.append({"assertion": n, "name": name, "status": "FAIL", "message": exc.message})
            failures.append(exc)
    if failures:
        raise DataLeakError(
            f"{len(failures)}/9 leak assertion(s) failed: " + " | ".join(f.message for f in failures),
            context={"results": results},
        )
    return results


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.check_splits", description=__doc__.splitlines()[0])
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, default=None,
        help="report directory (default: --tiles; required when the tiles are read-only, e.g. /kaggle/input)",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry(("out", "tiles"), command="check_splits")
def main(argv: list[str]) -> CliResult:
    """CLI entry point (report written to ``--out``, falling back to the tiles directory)."""
    args = _parse_args(argv)
    setup_logging(None, args.log_level)
    results = run_all_checks(load_inputs(args.meta, args.tiles))
    summary = [f"check_splits: {sum(r['status'] == 'PASS' for r in results)}/9 PASS"]
    summary += [f"  [{r['assertion']}] {r['status']} {r['name']}" for r in results]
    return CliResult(status="PASS", details={"results": results}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
