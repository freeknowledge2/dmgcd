"""Deterministic event folds of research protocol 2.0 (Phase 01, task P01-2). Pure Python + NumPy, CPU only.

The 11 R-core BRIGHT events are partitioned into three disjoint groups:

* ``T``: training-only events;
* ``A``: selection fold (campaign 1 trains on ``T`` and selects architectures / hyperparameters on ``A``);
* ``B``: decision fold (H1/H2 are decided on ``B`` with models trained on ``T + A``).

Design "nested" (default, recommended): ``B`` is absent from campaign 1 entirely (neither in training nor in
evaluation), so fold-B data cannot influence the architecture choice. Design "shared" trains campaign 1 on
``R-core - A`` (which includes ``B``); it is supported only to quantify the alternative and limits the claims.

Assignment rule (fixed before any run, uses only data composition, never model results):

1. ``|A| = n_a``, ``|B| = n_b``;
2. every event in ``A`` has its hazard type present in its training set (``T`` for nested); every event in ``B`` has
   its hazard type present in ``T + A``;
3. ``A`` and ``B`` each contain at least ``min_supported_events`` (default 3 = all) events with >= ``min_components`` GT components
   of damaged or destroyed;
4. ``A`` and ``B`` each contain at most ``max_large_per_fold`` events from ``large_events``;
5. the training set of campaign 1 keeps at least ``min_train_tile_share`` of the R-core tiles;
6. ``A`` and ``B`` each contain at least two hazard types.

All valid ``(A, B)`` pairs are enumerated in canonical order and one is drawn with ``numpy.random.default_rng(seed)``.
The output records the seed, the number of valid partitions, the rule parameters and the sha256 of the input table.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dmgcd.errors import DataIntegrityError

__all__ = ["R_CORE", "FoldRule", "EventInfo", "read_composition", "valid_partitions", "assign_folds", "folds_sha256"]

R_CORE = (
    "bata-explosion", "beirut-explosion", "congo-volcano", "haiti-earthquake", "hawaii-wildfire", "la_palma-volcano",
    "libya-flood", "marshall-wildfire", "morocco-earthquake", "noto-earthquake", "turkey-earthquake",
)
_REQUIRED = ("event", "hazard", "n_tiles", "n_comp_damaged", "n_comp_destroyed", "source")


@dataclass(frozen=True)
class EventInfo:
    """Composition of one event (GT component counts are the building proxy of :mod:`dmgcd.metrics_v2`)."""

    event: str
    hazard: str
    n_tiles: int
    n_comp_damaged: int
    n_comp_destroyed: int
    source: str


@dataclass(frozen=True)
class FoldRule:
    """Parameters of the assignment rule (registered in the protocol before the script runs)."""

    n_a: int = 3
    n_b: int = 3
    design: str = "nested"
    min_components: int = 50
    min_supported_events: int = 3
    large_events: tuple[str, ...] = ("turkey-earthquake", "la_palma-volcano", "morocco-earthquake")
    max_large_per_fold: int = 1
    min_train_tile_share: float = 0.40
    min_hazards_per_fold: int = 2
    seed: int = 20261216
    excluded_from_eval: tuple[str, ...] = field(default_factory=tuple)

    def check(self) -> None:
        """Raise DataIntegrityError on inconsistent parameters."""
        if self.design not in ("nested", "shared"):
            raise DataIntegrityError(f"design must be 'nested' or 'shared', got {self.design!r}", context={})
        if self.n_a < 1 or self.n_b < 1 or self.n_a + self.n_b >= len(R_CORE):
            raise DataIntegrityError(f"invalid fold sizes n_a={self.n_a}, n_b={self.n_b} for {len(R_CORE)} events", context={})
        if not 0 <= self.min_train_tile_share < 1:
            raise DataIntegrityError(f"min_train_tile_share must be in [0, 1), got {self.min_train_tile_share}", context={})


def read_composition(path: Path) -> list[EventInfo]:
    """Read the composition CSV (columns ``event, hazard, n_tiles, n_comp_damaged, n_comp_destroyed, source``).

    Raises:
        DataIntegrityError: missing file/columns, unknown or missing R-core events, negative counts.
    """
    if not path.is_file():
        raise DataIntegrityError(f"composition table not found: {path}", context={"path": str(path)})
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or any(c not in rows[0] for c in _REQUIRED):
        raise DataIntegrityError(f"{path} must have columns {list(_REQUIRED)}", context={"path": str(path)})
    out = []
    for r in rows:
        info = EventInfo(r["event"], r["hazard"], int(r["n_tiles"]), int(r["n_comp_damaged"]), int(r["n_comp_destroyed"]), r["source"])
        if min(info.n_tiles, info.n_comp_damaged, info.n_comp_destroyed) < 0:
            raise DataIntegrityError(f"negative count for {info.event} in {path}", context={"event": info.event})
        out.append(info)
    names = {e.event for e in out}
    if names != set(R_CORE):
        raise DataIntegrityError(f"composition must list exactly the R-core events; missing {sorted(set(R_CORE) - names)}, "
                                 f"extra {sorted(names - set(R_CORE))}", context={"path": str(path)})
    return sorted(out, key=lambda e: e.event)


def _supported(e: EventInfo, k: int) -> bool:
    return e.n_comp_damaged >= k or e.n_comp_destroyed >= k


def _ok(a: Sequence[EventInfo], b: Sequence[EventInfo], rest: Sequence[EventInfo], rule: FoldRule, total_tiles: int) -> bool:
    train1 = list(rest) if rule.design == "nested" else list(rest) + list(b)
    train2 = list(rest) + list(a)
    hz1 = {e.hazard for e in train1}
    hz2 = {e.hazard for e in train2}
    if any(e.hazard not in hz1 for e in a) or any(e.hazard not in hz2 for e in b):
        return False
    for fold in (a, b):
        if sum(_supported(e, rule.min_components) for e in fold) < rule.min_supported_events:
            return False
        if sum(e.event in rule.large_events for e in fold) > rule.max_large_per_fold:
            return False
        if len({e.hazard for e in fold}) < rule.min_hazards_per_fold:
            return False
        if any(e.event in rule.excluded_from_eval for e in fold):
            return False
    return sum(e.n_tiles for e in train1) >= rule.min_train_tile_share * total_tiles


def valid_partitions(events: Sequence[EventInfo], rule: FoldRule) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """All valid ``(A, B)`` pairs (sorted event names) in canonical order."""
    rule.check()
    ev = sorted(events, key=lambda e: e.event)
    total = sum(e.n_tiles for e in ev)
    out = []
    for a in itertools.combinations(ev, rule.n_a):
        rest_a = [e for e in ev if e not in a]
        for b in itertools.combinations(rest_a, rule.n_b):
            rest = [e for e in rest_a if e not in b]
            if _ok(a, b, rest, rule, total):
                out.append((tuple(e.event for e in a), tuple(e.event for e in b)))
    return out


def folds_sha256(obj: Any) -> str:
    """sha256 of the canonical JSON of ``obj``."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def assign_folds(events: Sequence[EventInfo], rule: FoldRule, *, composition_sha256: str) -> dict[str, Any]:
    """Draw one valid partition with the rule's seed and return the fold record.

    Raises:
        DataIntegrityError: no valid partition (the rule must be revised and re-registered).
    """
    parts = valid_partitions(events, rule)
    if not parts:
        raise DataIntegrityError("no partition satisfies the fold rule; revise and re-register the rule", context=asdict(rule))
    idx = int(np.random.default_rng(rule.seed).integers(len(parts)))
    a, b = parts[idx]
    t = tuple(sorted(set(e.event for e in events) - set(a) - set(b)))
    hazards = {e.event: e.hazard for e in events}
    sources = sorted({e.source for e in events})
    record = {
        "schema": "dmgcd.folds_v2/1",
        "rule": asdict(rule),
        "composition_sha256": composition_sha256,
        "composition_sources": sources,
        "n_valid_partitions": len(parts),
        "drawn_index": idx,
        "T": list(t), "A": list(a), "B": list(b),
        "campaign1_train": list(t) if rule.design == "nested" else sorted(t + b),
        "campaign1_select": list(a),
        "campaign2_train": sorted(t + a),
        "campaign2_decide": list(b),
        "hazard": hazards,
        "access": {
            "B": "no access in campaign 1 (training, evaluation, logging); decision only, models frozen, last.pt",
            "A": "selection of architecture, hyperparameters and cut-offs; never used to report H1/H2",
            "holdouts": "see holdout_manifest.json and dmgcd.access_lock",
        },
    }
    record["folds_sha256"] = folds_sha256({k: record[k] for k in ("rule", "composition_sha256", "T", "A", "B")})
    return record
