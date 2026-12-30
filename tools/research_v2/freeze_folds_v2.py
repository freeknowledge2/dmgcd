"""Draw and freeze the DMGCD 2.0 event folds once, from the K01 dataset manifest (P02-3, Kaggle stage K02). CPU only.

Preconditions (each refusal exits with code 3 and writes report.json):

1. ``configs/v2/fold_assignment_prereg.json`` is APPROVED by the owner and unchanged since (rule, seed, fold code
   ``src/dmgcd/folds_v2.py`` and the amendments A1–A3 document, all by sha256);
2. the K01 stage report has verdict PASS and names the sha256 of the manifest found in ``--data-root``;
3. ``composition.csv`` in the data root was written from that manifest (its ``source`` column carries the sha256);
4. neither the output directory nor the repository (``configs/v2/frozen/folds_v2_frozen.json``, committed after the
   first K02 PASS) holds an earlier draw; a re-run reports whether it would reproduce the stored draw bit for bit and
   never replaces it.

Then exactly one draw with the registered seed (``dmgcd.folds_v2.assign_folds``). Post-draw checks: no event in two
folds, no geographic footprint overlap between events of different folds, no near-duplicate pre images across folds (equal
8x8 aHash confirmed by a 32x32 thumbnail difference, computed by K01), every tile of the manifest in exactly one fold list. A failing check stops with verdict FAIL and no
re-draw.

Outputs in ``--out``: ``fold_T.txt``, ``fold_A.txt``, ``fold_B.txt`` (sorted tile ids), ``folds_v2_frozen.json``,
``dataset_lock.json`` (roles train / selection / decision), ``access_policy_frozen.json`` (``protected_events.fold_B``
set), ``fold_stats_TA.json`` (class pixels and GT components of T and A) and ``sealed/fold_B_stats.json`` (the same for
B; only its sha256 and pass/fail flags enter the report, so fold-B label statistics are not shown to model selection).

``python tools/research_v2/freeze_folds_v2.py --data-root <K01 out> --k01-report <K01 stage_report.json> --out <dir>``
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import sys
from pathlib import Path
from typing import Any

from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, cli_entry
from dmgcd.folds_v2 import R_CORE, assign_folds, read_composition
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.platform_utils import project_root
from dmgcd.v2.dataset_lock import MANIFEST_NAME
from dmgcd.v2.manifest import build_lock, canonical_json, write_lock
from dmgcd.v2.prereg import PREREG_PATH, check_approved, load_prereg, rule_from_prereg

FOLDS = ("T", "A", "B")
ROLES = {"T": "train", "A": "selection", "B": "decision"}


def _overlap(a: list[float], b: list[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _fold_stats(tiles: list[dict[str, Any]]) -> dict[str, Any]:
    px = {k: sum(int(t["px"][k]) for t in tiles) for k in ("0", "1", "2", "3", "255")}
    comp = {k: sum(int(t["components"][k]) for t in tiles) for k in ("1", "2", "3")}
    bld = px["1"] + px["2"] + px["3"]
    return {"n_tiles": len(tiles), "events": sorted({t["event"] for t in tiles}), "px": px, "components": comp,
            "damaged_share_of_building_px": px["2"] / bld if bld else None,
            "destroyed_share_of_building_px": px["3"] / bld if bld else None}


EXCLUSION_SOURCE = "validation.cross_event_near_duplicates"


def _pre_draw_exclusions(prereg: dict[str, Any], man: dict[str, Any]) -> tuple[set[str], dict[str, Any] | None]:
    """Tiles removed before the draw by the pre-registered ``pre_draw_exclusions`` rule (absent: none).

    The only supported source is the K01 manifest's confirmed cross-event near-duplicate pre images (both tiles of
    every pair); it depends on pre images only, never on labels, metrics or model outputs.
    """
    cfg = prereg.get("pre_draw_exclusions")
    if not cfg:
        return set(), None
    if not isinstance(cfg, dict) or cfg.get("source") != EXCLUSION_SOURCE or cfg.get("tiles") != "both_of_each_pair":
        raise ConfigMismatchError(f"pre_draw_exclusions {cfg!r}: expected source {EXCLUSION_SOURCE!r} and tiles 'both_of_each_pair'",
                                  context={})
    pairs = man["validation"]["cross_event_near_duplicates"]
    excluded = {p[0] for p in pairs} | {p[1] for p in pairs}
    known = {t["tile_id"] for t in man["tiles"]}
    if not excluded <= known:
        raise DataIntegrityError(f"near-duplicate tiles {sorted(excluded - known)[:5]} are not in the manifest", context={})
    return excluded, {"source": EXCLUSION_SOURCE, "pairs": pairs, "tile_ids": sorted(excluded), "n_tiles": len(excluded)}


def _effective_composition(events: list[Any], tiles: list[dict[str, Any]], path: Path, msha: str, n_excluded: int) -> Path:
    """composition.csv recomputed from the manifest tiles left after the pre-draw exclusions (same columns)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["event", "hazard", "n_tiles", "n_comp_damaged", "n_comp_destroyed", "source"])
    for e in events:
        ts = [t for t in tiles if t["event"] == e.event]
        w.writerow([e.event, e.hazard, len(ts), sum(int(t["components"]["2"]) for t in ts), sum(int(t["components"]["3"]) for t in ts),
                    f"DATASET_MANIFEST.json sha256 {msha} minus {n_excluded} pre-draw excluded tiles"])
    atomic_write_text(path, buf.getvalue())
    return path


COMMITTED_FROZEN = Path("configs") / "v2" / "frozen" / "folds_v2_frozen.json"  # committed after the first K02 PASS (runbook)


def freeze(data_root: Path, k01_report: Path, out: Path, prereg_path: Path, policy_path: Path) -> dict[str, Any]:
    """All checks, the single draw and the frozen outputs; returns the report details."""
    prereg = load_prereg(prereg_path)
    approval = check_approved(prereg, root=prereg_path.resolve().parents[2])
    rule = rule_from_prereg(prereg)
    k01 = json.loads(Path(k01_report).read_text(encoding="utf-8"))
    manifest = Path(data_root) / MANIFEST_NAME
    msha = sha256_file(manifest)
    if k01.get("verdict") != "PASS":
        raise DataIntegrityError(f"K01 verdict is {k01.get('verdict')!r}, PASS required before the fold draw", context={})
    if k01.get("manifest_sha256") != msha:
        raise DataIntegrityError(f"manifest sha256 {msha[:12]}... differs from K01's {str(k01.get('manifest_sha256'))[:12]}...", context={})
    comp_path = Path(data_root) / "composition.csv"
    events = read_composition(comp_path)
    if any(msha not in e.source for e in events):
        raise DataIntegrityError("composition.csv was not written from this manifest (source column lacks its sha256)", context={})
    man = json.loads(manifest.read_text(encoding="utf-8"))
    excluded, exclusion_rec = _pre_draw_exclusions(prereg, man)
    if excluded:
        out.mkdir(parents=True, exist_ok=True)
        man["tiles"] = [t for t in man["tiles"] if t["tile_id"] not in excluded]
        comp_path = _effective_composition(events, man["tiles"], out / "composition_effective.csv", msha, len(excluded))
        events = read_composition(comp_path)
        exclusion_rec["composition_effective_sha256"] = sha256_file(comp_path)
    rec = assign_folds(events, rule, composition_sha256=sha256_file(comp_path))
    folds = {f: set(rec[f]) for f in FOLDS}
    record = {**rec, "status": "FROZEN", "dataset_manifest_sha256": msha, "prereg_sha256": sha256_file(prereg_path),
              "prereg_approval": approval, "pre_draw_exclusions": exclusion_rec}
    frozen_path = out / "folds_v2_frozen.json"
    committed = prereg_path.resolve().parents[2] / COMMITTED_FROZEN
    for existing in (frozen_path, committed):  # the committed copy also stops re-draws in fresh (empty) Kaggle sessions
        if existing.exists():
            old = json.loads(existing.read_text(encoding="utf-8"))
            same = all(old.get(k) == record[k] for k in ("T", "A", "B", "folds_sha256", "dataset_manifest_sha256", "drawn_index"))
            raise DataIntegrityError(f"{existing} already exists (draw {'reproduced identically' if same else 'DIFFERS'}); "
                                     "a frozen draw is never replaced", context={"reproduced": same, "path": str(existing)})
    checks: dict[str, Any] = {}
    seen = [e for f in FOLDS for e in folds[f]]
    checks["disjoint_events"] = len(seen) == len(set(seen)) and set(seen) == set(R_CORE)
    fold_of = {e: f for f in FOLDS for e in folds[f]}
    cross_geo = [[a, b] for a, b in itertools.combinations(sorted(R_CORE), 2)
                 if fold_of[a] != fold_of[b] and _overlap(man["events"][a]["footprint_4326"], man["events"][b]["footprint_4326"])]
    checks["cross_fold_geo_overlaps"] = cross_geo
    ev_of = {t["tile_id"]: t["event"] for t in man["tiles"]}
    near = [p for p in man["validation"]["cross_event_near_duplicates"] if p[0] not in excluded and p[1] not in excluded]
    checks["cross_fold_near_duplicates"] = [p for p in near if fold_of[ev_of[p[0]]] != fold_of[ev_of[p[1]]]]
    checks["cross_fold_ahash_collisions_unconfirmed"] = sum(  # informative: equal 64-bit hash, thumbnails differ
        len({fold_of[e] for e in evs}) > 1 for _, evs in man["validation"]["cross_event_ahash_collisions"])
    tiles_by_fold = {f: sorted(t["tile_id"] for t in man["tiles"] if t["event"] in folds[f]) for f in FOLDS}
    checks["all_tiles_assigned_once"] = sum(len(v) for v in tiles_by_fold.values()) == len(man["tiles"]) == len(
        {t["tile_id"] for t in man["tiles"]})
    checks["manifest_validation_problems"] = man["validation"]["n_problem_tiles"]
    ok = (checks["disjoint_events"] and not cross_geo and not checks["cross_fold_near_duplicates"]
          and checks["all_tiles_assigned_once"] and checks["manifest_validation_problems"] == 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sealed").mkdir(exist_ok=True)
    lists = {}
    for f in FOLDS:
        p = out / f"fold_{f}.txt"
        atomic_write_text(p, "\n".join(tiles_by_fold[f]) + "\n")
        lists[f"fold_{f}"] = (p, ROLES[f])
    tiles = {f: [t for t in man["tiles"] if t["event"] in folds[f]] for f in FOLDS}
    stats_ta = {f: _fold_stats(tiles[f]) for f in ("T", "A")}
    atomic_write_json(out / "fold_stats_TA.json", stats_ta)
    sealed = out / "sealed" / "fold_B_stats.json"
    atomic_write_text(sealed, canonical_json({"warning": "SEALED: fold-B label statistics; not for model selection",
                                              "B": _fold_stats(tiles["B"])}))
    record["post_draw_checks"] = checks
    record["list_sha256"] = {f"fold_{f}": sha256_file(lists[f"fold_{f}"][0]) for f in FOLDS}
    if not ok:
        record["status"] = "FAILED_POST_DRAW_CHECKS"
        atomic_write_json(frozen_path, record)
        raise DataIntegrityError(f"post-draw checks failed: {checks}; no re-draw, owner decision required", context=checks)
    atomic_write_json(frozen_path, record)
    lock = build_lock(manifest_sha256=msha, lists=lists, folds_doc_sha256=sha256_file(frozen_path),
                      prereg_sha256=record["prereg_sha256"], note="DMGCD 2.0 folds frozen by freeze_folds_v2.py (K02)")
    lock_sha = write_lock(out / "dataset_lock.json", lock)
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    policy["protected_events"]["fold_B"] = sorted(folds["B"])
    atomic_write_json(out / "access_policy_frozen.json", policy)
    return {"T": rec["T"], "A": rec["A"], "B": rec["B"], "n_valid_partitions": rec["n_valid_partitions"],
            "drawn_index": rec["drawn_index"], "folds_sha256": rec["folds_sha256"], "dataset_manifest_sha256": msha,
            "dataset_lock_sha256": lock_sha, "folds_doc_sha256": sha256_file(frozen_path),
            "n_tiles": {f: len(tiles_by_fold[f]) for f in FOLDS}, "post_draw_checks": checks,
            "fold_B_sealed_stats_sha256": sha256_file(sealed), "stats_TA": stats_ta}


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--k01-report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, default=project_root() / PREREG_PATH)
    ap.add_argument("--policy", type=Path, default=project_root() / "configs" / "v2" / "access_policy.json")
    return ap.parse_args(argv)


@cli_entry("out", command="freeze_folds_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Check the preconditions, draw once and freeze."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    res = freeze(a.data_root, a.k01_report, a.out, a.prereg, a.policy)
    return CliResult(status="FROZEN", details=res,
                     summary=[f"T={res['T']}", f"A={res['A']}", "B: 3 events (names in folds_v2_frozen.json; label statistics sealed)",
                              f"valid partitions {res['n_valid_partitions']}, folds sha256 {res['folds_sha256'][:16]}..."])


if __name__ == "__main__":
    raise SystemExit(main())
