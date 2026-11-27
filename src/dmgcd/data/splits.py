"""Group-wise BRIGHT splits computed BEFORE tiling (IID: spatial blocks + buffer; OOD: pinned events).

``python -m dmgcd.data.splits --config ... --manifest <meta>/manifest_raw.parquet --out <meta> [--event-folds K]``

1. Pinned events are validated: ``ood_test_events`` within ``event_types`` and disjoint from
   ``restricted_events``; the share of building components of ood_test in R-core (all non-restricted
   events) lies in ``ood_building_share``; each ood_test event has another event of the same type in
   R-core minus ood_test. Violations -> ConfigMismatchError with a table.
2. ``restricted_events`` -> split ``ood_ext``; ``ood_test_events`` -> ``ood_test``.
3. IID pool, per event, in the event's metric CRS (``metric_epsg`` from the inventory): block =
   ``(floor(cx/B), floor(cy/B))``; union-find joins images of one block and images whose footprints
   OVERLAP by >= ``overlap_merge_min_frac`` of the smaller footprint (touching is not overlapping), so
   overlapping images from different blocks merge their blocks into one group.
4. Groups are assigned greedily by building components (descending) to train / val_iid / test_iid
   towards ``iid_ratios`` (ties broken by ``split_seed``); events with < 3 groups go entirely to train.
5. Buffer: a val_iid / test_iid image closer than ``buffer_m`` to any train image of the same event
   becomes ``discard``; > 25 % discarded in an event -> WARNING (consider a larger ``spatial_block_m``).
6. Outputs: ``splits.parquet``, ``splits_bright.yaml``, ``class_hist_split.csv`` (+ ``event_folds.yaml``).
"""

from __future__ import annotations

import argparse
import logging
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmgcd.config import config_hash
from dmgcd.data.bright_source import BrightDataConfig, load_bright_config
from dmgcd.data.inventory import class_hist_by
from dmgcd.data.tables import atomic_write_csv, atomic_write_parquet, atomic_write_yaml, read_parquet
from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, cli_entry
from dmgcd.io_utils import sha256_file
from dmgcd.logging_utils import setup_logging

__all__ = [
    "SPLITS",
    "USED_SPLITS",
    "IID_SPLITS",
    "DISCARD_WARN_FRAC",
    "validate_pinned_events",
    "UnionFind",
    "footprint_boxes",
    "iid_groups",
    "assign_groups",
    "apply_buffer",
    "make_splits",
    "event_folds",
    "run_splits",
    "main",
]

log = logging.getLogger(__name__)

SPLITS = ("train", "val_iid", "test_iid", "ood_test", "ood_ext", "discard")
USED_SPLITS = ("train", "val_iid", "test_iid", "ood_test", "ood_ext")
IID_SPLITS = ("train", "val_iid", "test_iid")
DISCARD_WARN_FRAC = 0.25
_BM = ["bm_minx", "bm_miny", "bm_maxx", "bm_maxy"]


def validate_pinned_events(manifest: pd.DataFrame, cfg: BrightDataConfig) -> list[dict[str, Any]]:
    """Check the pinned OOD design against the data; returns the validation table.

    Raises:
        ConfigMismatchError: any rule is broken (the message contains the table).
    """
    problems: list[str] = []
    ood = list(cfg.ood_test_events)
    restricted = set(cfg.restricted_events)
    for e in ood:
        if e not in cfg.event_types:
            problems.append(f"ood_test event {e} not in event_types")
        if e in restricted:
            problems.append(f"ood_test event {e} is also restricted")
    present = set(manifest["event"])
    missing = [e for e in ood if e not in present]
    if missing:
        problems.append(f"ood_test events absent from the manifest: {missing}")
    r_core = manifest[~manifest["event"].isin(restricted)]
    comp_core = int(r_core["n_components"].sum())
    comp_ood = int(r_core[r_core["event"].isin(ood)]["n_components"].sum())
    share = comp_ood / comp_core if comp_core else 0.0
    lo, hi = cfg.ood_building_share
    if not lo <= share <= hi:
        problems.append(f"ood_test component share {share:.4f} outside {list(cfg.ood_building_share)}")
    peers_pool = r_core[~r_core["event"].isin(ood)]
    types_by_event = {e: cfg.event_types[e] for e in peers_pool["event"].unique()}
    table: list[dict[str, Any]] = []
    for e in ood:
        etype = cfg.event_types.get(e, "?")
        peers = sorted(p for p, t in types_by_event.items() if t == etype)
        comps = int(r_core[r_core["event"] == e]["n_components"].sum())
        if not peers:
            problems.append(f"ood_test event {e} ({etype}) has no same-type event in R-core outside ood_test")
        table.append(
            {
                "event": e,
                "type": etype,
                "n_components": comps,
                "share_of_rcore": comps / comp_core if comp_core else 0.0,
                "same_type_train_events": peers,
            }
        )
    table.append({"event": "TOTAL ood_test", "n_components": comp_ood, "share_of_rcore": share, "rcore_components": comp_core})
    if problems:
        lines = "\n".join(f"  {r}" for r in table)
        raise ConfigMismatchError(
            "pinned OOD events violate the design: " + "; ".join(problems) + "\n" + lines,
            context={"problems": problems, "table": table},
        )
    return table


class UnionFind:
    """Union-find with path compression over ``0..n-1``."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        """Root of ``x``."""
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets of ``a`` and ``b`` (smaller root index wins, deterministic)."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def footprint_boxes(df: pd.DataFrame) -> np.ndarray:
    """Shapely boxes from the metric footprint columns ``bm_*`` (one per row)."""
    import shapely

    return shapely.box(df["bm_minx"].to_numpy(), df["bm_miny"].to_numpy(), df["bm_maxx"].to_numpy(), df["bm_maxy"].to_numpy())


def iid_groups(event_df: pd.DataFrame, block_m: float, min_overlap_frac: float) -> list[str]:
    """Group ids of one event's images (same order as ``event_df``): blocks merged by footprint overlap."""
    import shapely
    from shapely import STRtree

    n = len(event_df)
    event = str(event_df["event"].iloc[0])
    uf = UnionFind(n)
    blocks = list(zip(np.floor(event_df["cx_m"].to_numpy() / block_m).astype(np.int64),
                      np.floor(event_df["cy_m"].to_numpy() / block_m).astype(np.int64)))
    first_in_block: dict[tuple[int, int], int] = {}
    for i, b in enumerate(blocks):
        if b in first_in_block:
            uf.union(first_in_block[b], i)
        else:
            first_in_block[b] = i
    boxes = footprint_boxes(event_df)
    areas = shapely.area(boxes)
    tree = STRtree(boxes)
    pairs = tree.query(boxes, predicate="intersects")
    for i, j in zip(pairs[0].tolist(), pairs[1].tolist()):
        if i >= j:
            continue
        inter = float(shapely.area(shapely.intersection(boxes[i], boxes[j])))
        smaller = float(min(areas[i], areas[j]))
        if smaller > 0 and inter / smaller >= min_overlap_frac and inter > 0:
            uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    raw_ids = event_df["raw_id"].tolist()
    first_raw: dict[int, str] = {}
    for r, rid in zip(roots, raw_ids):
        if r not in first_raw or rid < first_raw[r]:
            first_raw[r] = rid
    order = {r: k for k, r in enumerate(sorted(first_raw, key=lambda r: first_raw[r]))}
    return [f"{event}:g{order[r]:04d}" for r in roots]


def _event_rng(seed: int, event: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(event.encode("utf-8"))])


def assign_groups(
    groups: pd.DataFrame, ratios: dict[str, float], seed: int, event: str
) -> tuple[dict[str, str], list[str]]:
    """Greedy assignment of one event's groups to train/val_iid/test_iid.

    Args:
        groups: columns ``group_id, n_components, n_images``.
        ratios: ``{"train": .., "val_iid": .., "test_iid": ..}``.
        seed: tie-breaking seed.
        event: event name (part of the RNG seed).

    Returns:
        ``({group_id: split}, warnings)``.
    """
    warnings: list[str] = []
    if len(groups) < 3:
        warnings.append(f"{event}: only {len(groups)} group(s); the whole event goes to train")
        return {g: "train" for g in groups["group_id"]}, warnings
    rng = _event_rng(seed, event)
    g = groups.copy()
    g["tie"] = rng.permutation(len(g))
    g = g.sort_values(["n_components", "n_images", "tie"], ascending=[False, False, True]).reset_index(drop=True)
    total_comp = float(g["n_components"].sum())
    total_img = float(g["n_images"].sum())
    comp = {s: 0.0 for s in IID_SPLITS}
    img = {s: 0.0 for s in IID_SPLITS}
    out: dict[str, str] = {}
    for row in g.itertuples(index=False):
        if row.n_components > 0 and total_comp > 0:
            need = {s: ratios[s] * total_comp - comp[s] for s in IID_SPLITS}
        else:
            need = {s: ratios[s] * total_img - img[s] for s in IID_SPLITS}
        best = max(need.values())
        tied = [s for s in IID_SPLITS if math.isclose(need[s], best, rel_tol=0.0, abs_tol=1e-9)]
        split = tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
        out[row.group_id] = split
        comp[split] += float(row.n_components)
        img[split] += float(row.n_images)
    for s in ("val_iid", "test_iid"):
        if s not in out.values():
            train_groups = g[g["group_id"].map(out) == "train"].sort_values(["n_components", "n_images", "tie"])
            if len(train_groups) >= 2:
                moved = str(train_groups["group_id"].iloc[0])
                out[moved] = s
                warnings.append(f"{event}: {s} was empty; moved smallest train group {moved} to it")
    return out, warnings


def apply_buffer(event_df: pd.DataFrame, buffer_m: float) -> tuple[pd.Series, pd.Series]:
    """Distance of each val/test image to the nearest train footprint and the buffered split.

    Returns:
        ``(split, dist_to_train_m)`` aligned with ``event_df`` (distance NaN for non val/test rows or
        when the event has no train image).
    """
    from shapely import STRtree

    split = event_df["split"].copy()
    dist = pd.Series(np.nan, index=event_df.index, dtype="float64")
    train = event_df[event_df["split"] == "train"]
    evalset = event_df[event_df["split"].isin(("val_iid", "test_iid"))]
    if train.empty or evalset.empty:
        return split, dist
    tree = STRtree(footprint_boxes(train))
    boxes = footprint_boxes(evalset)
    idx, d = tree.query_nearest(boxes, return_distance=True, all_matches=False)
    per_input = np.full(len(evalset), np.nan)
    per_input[idx[0]] = d
    if np.isnan(per_input).any():
        raise DataIntegrityError(
            f"query_nearest returned no distance for {int(np.isnan(per_input).sum())} footprint(s)",
            context={"event": str(event_df["event"].iloc[0])},
        )
    dist.loc[evalset.index] = per_input
    too_close = evalset.index[per_input < buffer_m]
    split.loc[too_close] = "discard"
    return split, dist


def make_splits(manifest: pd.DataFrame, cfg: BrightDataConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute the split table; returns ``(splits_df, info)`` where ``info`` holds counts and warnings."""
    validation = validate_pinned_events(manifest, cfg)
    df = manifest.sort_values(["event", "idx"]).reset_index(drop=True).copy()
    df["split"] = ""
    df["group_id"] = ""
    df["dist_to_train_m"] = np.nan
    warnings: list[str] = []
    discard_info: dict[str, dict[str, Any]] = {}
    ratios = cfg.iid_ratios.as_dict()
    for event, sub in df.groupby("event", sort=True):
        idx = sub.index
        if event in cfg.restricted_events:
            df.loc[idx, "split"] = "ood_ext"
            df.loc[idx, "group_id"] = f"{event}:ood"
            continue
        if event in cfg.ood_test_events:
            df.loc[idx, "split"] = "ood_test"
            df.loc[idx, "group_id"] = f"{event}:ood"
            continue
        gids = iid_groups(sub, cfg.spatial_block_m, cfg.overlap_merge_min_frac)
        df.loc[idx, "group_id"] = gids
        gstats = (
            df.loc[idx].groupby("group_id").agg(n_components=("n_components", "sum"), n_images=("raw_id", "size")).reset_index()
        )
        assignment, w = assign_groups(gstats, ratios, cfg.split_seed, str(event))
        warnings += w
        df.loc[idx, "split"] = df.loc[idx, "group_id"].map(assignment)
        new_split, dist = apply_buffer(df.loc[idx], cfg.buffer_m)
        df.loc[idx, "split"] = new_split
        df.loc[idx, "dist_to_train_m"] = dist
        n_eval = int(dist.notna().sum())
        n_disc = int((new_split == "discard").sum())
        frac = n_disc / n_eval if n_eval else 0.0
        discard_info[str(event)] = {"n_val_test_before_buffer": n_eval, "n_discard": n_disc, "frac_discard": frac}
        if frac > DISCARD_WARN_FRAC:
            msg = (
                f"{event}: {n_disc}/{n_eval} ({frac:.0%}) val/test images discarded by the {cfg.buffer_m} m buffer; "
                f"consider a larger spatial_block_m (now {cfg.spatial_block_m})"
            )
            warnings.append(msg)
    for w in warnings:
        log.warning(w)
    bad = sorted(set(df["split"]) - set(SPLITS))
    if bad:
        raise DataIntegrityError(f"internal error: unknown split labels {bad}", context={"labels": bad})
    info = {"validation": validation, "warnings": warnings, "discard": discard_info}
    return df, info


def event_folds(manifest: pd.DataFrame, cfg: BrightDataConfig, k: int) -> list[dict[str, Any]]:
    """``k`` folds of R-core minus ood_test events, balanced by event type (round-robin over type-sorted events).

    Raises:
        ConfigMismatchError: ``k`` < 2 or larger than the number of eligible events.
    """
    eligible = sorted(
        e for e in manifest["event"].unique() if e not in cfg.restricted_events and e not in cfg.ood_test_events
    )
    if k < 2 or k > len(eligible):
        raise ConfigMismatchError(
            f"--event-folds must be in [2, {len(eligible)}], got {k}", context={"k": k, "n_events": len(eligible)}
        )
    ordered = sorted(eligible, key=lambda e: (cfg.event_types[e], e))
    folds: list[list[str]] = [[] for _ in range(k)]
    for i, e in enumerate(ordered):
        folds[i % k].append(e)
    return [{"fold": i, "events": f, "types": sorted({cfg.event_types[e] for e in f})} for i, f in enumerate(folds)]


def _counts(df: pd.DataFrame) -> dict[str, Any]:
    by_split = {
        s: {"images": int((df["split"] == s).sum()), "components": int(df.loc[df["split"] == s, "n_components"].sum())}
        for s in SPLITS
    }
    per_event: dict[str, dict[str, int]] = defaultdict(dict)
    for (ev, s), n in df.groupby(["event", "split"]).size().items():
        per_event[str(ev)][str(s)] = int(n)
    return {"by_split": by_split, "per_event": dict(sorted(per_event.items()))}


def run_splits(cfg: BrightDataConfig, manifest_path: Path, out_dir: Path, *, n_event_folds: int | None = None) -> dict[str, Any]:
    """Compute and write all split outputs; returns the ``splits_bright.yaml`` content."""
    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    manifest = read_parquet(manifest_path)
    if manifest.empty:
        raise DataIntegrityError(f"empty manifest {manifest_path}", context={"path": str(manifest_path)})
    df, info = make_splits(manifest, cfg)
    cols = ["raw_id", "event", "group_id", "split", "dist_to_train_m"]
    atomic_write_parquet(df[cols], out_dir / "splits.parquet")
    atomic_write_csv(class_hist_by(df, "split", cfg.class_values), out_dir / "class_hist_split.csv")
    counts = _counts(df)
    n_eval = sum(v["n_val_test_before_buffer"] for v in info["discard"].values())
    n_disc = sum(v["n_discard"] for v in info["discard"].values())
    events_by_split = {s: sorted(df.loc[df["split"] == s, "event"].unique().tolist()) for s in USED_SPLITS}
    doc: dict[str, Any] = {
        "version": 1,
        "hf_repo": cfg.hf_repo,
        "hf_revision": cfg.hf_revision,
        "split_seed": cfg.split_seed,
        "manifest_raw_sha256": sha256_file(manifest_path),
        "split_config_sha256": config_hash(cfg.split_config_dict()),
        "split_config": cfg.split_config_dict(),
        "events": {
            "r_core": sorted(e for e in df["event"].unique() if e not in cfg.restricted_events),
            "iid_pool": sorted(
                e for e in df["event"].unique() if e not in cfg.restricted_events and e not in cfg.ood_test_events
            ),
            "ood_test": sorted(cfg.ood_test_events),
            "ood_ext": sorted(e for e in df["event"].unique() if e in cfg.restricted_events),
            "by_split": events_by_split,
        },
        "counts": counts,
        "discard": {
            "total": n_disc,
            "val_test_before_buffer": n_eval,
            "pct_of_val_test": 100.0 * n_disc / n_eval if n_eval else 0.0,
            "per_event": info["discard"],
        },
        "pinned_validation": info["validation"],
        "warnings": info["warnings"],
    }
    if n_event_folds is not None:
        folds = event_folds(manifest, cfg, n_event_folds)
        atomic_write_yaml({"k": n_event_folds, "folds": folds}, out_dir / "event_folds.yaml")
        doc["event_folds_file"] = "event_folds.yaml"
    atomic_write_yaml(doc, out_dir / "splits_bright.yaml")
    return doc


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.data.splits", description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--event-folds", type=int, default=None)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(args.out, args.log_level)
    cfg = load_bright_config(args.config)
    doc = run_splits(cfg, args.manifest, args.out, n_event_folds=args.event_folds)
    bs = doc["counts"]["by_split"]
    summary = [
        "splits: " + " | ".join(f"{s} {bs[s]['images']} img/{bs[s]['components']} comp" for s in SPLITS),
        f"  discard {doc['discard']['total']} = {doc['discard']['pct_of_val_test']:.1f}% of val+test",
        *[f"  WARNING {w}" for w in doc["warnings"]],
        f"  -> {Path(args.out) / 'splits_bright.yaml'}",
    ]
    return CliResult(status="OK", details={"counts": doc["counts"]["by_split"], "discard": doc["discard"]["total"]}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
