"""CPU tests of protocol 2.0 folds (:mod:`dmgcd.folds_v2`), the access lock (:mod:`dmgcd.access_lock`) and the
composition / fold CLIs in ``tools/research_v2``."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dmgcd.access_lock import authorize, file_sha256, load_policy, read_log
from dmgcd.errors import DataIntegrityError, DataLeakError
from dmgcd.folds_v2 import R_CORE, EventInfo, FoldRule, assign_folds, read_composition, valid_partitions

ROOT = Path(__file__).resolve().parents[1]
HAZ = {"bata-explosion": "explosion", "beirut-explosion": "explosion", "congo-volcano": "volcano",
       "haiti-earthquake": "earthquake", "hawaii-wildfire": "wildfire", "la_palma-volcano": "volcano",
       "libya-flood": "flood", "marshall-wildfire": "wildfire", "morocco-earthquake": "earthquake",
       "noto-earthquake": "earthquake", "turkey-earthquake": "earthquake"}
TILES = {"bata-explosion": 107, "beirut-explosion": 133, "congo-volcano": 123, "haiti-earthquake": 73,
         "hawaii-wildfire": 65, "la_palma-volcano": 933, "libya-flood": 124, "marshall-wildfire": 77,
         "morocco-earthquake": 567, "noto-earthquake": 79, "turkey-earthquake": 1114}


def _events(supported: set[str] | None = None) -> list[EventInfo]:
    sup = set(R_CORE) if supported is None else supported
    return [EventInfo(e, HAZ[e], TILES[e], 100 if e in sup else 0, 100 if e in sup else 0, "synthetic") for e in R_CORE]


def _write_csv(path: Path, events: list[EventInfo]) -> Path:
    lines = ["event,hazard,n_tiles,n_comp_damaged,n_comp_destroyed,source"]
    lines += [f"{e.event},{e.hazard},{e.n_tiles},{e.n_comp_damaged},{e.n_comp_destroyed},{e.source}" for e in events]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_partitions_respect_rule() -> None:
    rule = FoldRule()
    parts = valid_partitions(_events(), rule)
    assert parts
    large = set(rule.large_events)
    for a, b in parts:
        assert not set(a) & set(b)
        assert len(set(a) & large) <= 1 and len(set(b) & large) <= 1
        assert "libya-flood" not in a and "libya-flood" not in b   # the only flood must stay in training
        t = set(R_CORE) - set(a) - set(b)
        assert {HAZ[e] for e in a} <= {HAZ[e] for e in t}           # nested: A hazards seen in T


def test_assignment_is_deterministic_and_seed_dependent(tmp_path: Path) -> None:
    ev = _events()
    r1 = assign_folds(ev, FoldRule(seed=1), composition_sha256="x")
    r2 = assign_folds(ev, FoldRule(seed=1), composition_sha256="x")
    assert r1 == r2
    draws = {tuple(assign_folds(ev, FoldRule(seed=s), composition_sha256="x")["B"]) for s in range(20)}
    assert len(draws) > 1
    assert set(r1["campaign1_train"]).isdisjoint(r1["B"])        # nested design: B absent from campaign 1
    shared = assign_folds(ev, FoldRule(seed=1, design="shared"), composition_sha256="x")
    assert set(shared["B"]) <= set(shared["campaign1_train"])


def test_support_constraint_and_no_valid_partition() -> None:
    few = _events(supported={"turkey-earthquake", "noto-earthquake"})
    with pytest.raises(DataIntegrityError):
        assign_folds(few, FoldRule(), composition_sha256="x")


def test_read_composition_validation(tmp_path: Path) -> None:
    p = _write_csv(tmp_path / "c.csv", _events())
    assert len(read_composition(p)) == 11
    bad = _write_csv(tmp_path / "bad.csv", _events()[:-1])
    with pytest.raises(DataIntegrityError):
        read_composition(bad)
    with pytest.raises(DataIntegrityError):
        read_composition(tmp_path / "missing.csv")


def _policy(tmp_path: Path, manifest_sha: str | None) -> dict:
    pol = {"schema": "dmgcd.access_policy/1", "splits": {
        "fold_B": {"allowed_purposes": ["h1_decision"], "allowed_phases": ["campaign2"], "max_reads_per_model": 1,
                   "manifest_sha256": manifest_sha},
        "holdout_x": {"allowed_purposes": ["final_confirmation"], "allowed_phases": ["confirmation"],
                      "max_reads_per_model": 1, "transductive_protocols": ["tta_bn_v1"]}}}
    p = tmp_path / "policy.json"
    p.write_text(json.dumps(pol), encoding="utf-8")
    return load_policy(p)


def test_access_lock_rules(tmp_path: Path) -> None:
    man = tmp_path / "manifest.json"
    man.write_text('{"tiles": []}', encoding="utf-8")
    pol = _policy(tmp_path, file_sha256(man))
    log = tmp_path / "access.jsonl"
    with pytest.raises(DataLeakError):           # fold B locked during campaign 1
        authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign1", model_hash="m1", log_path=log, manifest_path=man)
    with pytest.raises(DataLeakError):           # never for checkpoint selection
        authorize(pol, split="fold_B", purpose="checkpoint_selection", phase="campaign2", model_hash="m1", log_path=log, manifest_path=man)
    with pytest.raises(DataLeakError):           # calibration on a holdout
        authorize(pol, split="holdout_x", purpose="calibration", phase="confirmation", model_hash="m1", log_path=log)
    e = authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m1", log_path=log, manifest_path=man)
    assert e["protected"] and e["manifest_sha256"] == file_sha256(man)
    with pytest.raises(DataLeakError):           # repeated disclosure for the same frozen model
        authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m1", log_path=log, manifest_path=man)
    authorize(pol, split="holdout_x", purpose="adaptation", phase="confirmation", model_hash="m2", log_path=log,
              protocol_id="tta_bn_v1")
    with pytest.raises(DataLeakError):           # adaptation without a registered transductive protocol
        authorize(pol, split="holdout_x", purpose="adaptation", phase="confirmation", model_hash="m3", log_path=log)
    assert len(read_log(log)) == 2
    with pytest.raises(DataLeakError):          # fail-closed for unlisted splits
        authorize(pol, split="dev_iid", purpose="monitoring", phase="campaign1", model_hash="m1", log_path=log)


def test_access_lock_manifest_checks(tmp_path: Path) -> None:
    man = tmp_path / "manifest.json"
    man.write_text("a", encoding="utf-8")
    pol = _policy(tmp_path, "0" * 64)
    with pytest.raises(DataIntegrityError):
        authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m", log_path=tmp_path / "l", manifest_path=man)
    pol_null = _policy(tmp_path, None)
    with pytest.raises(DataIntegrityError):      # manifest not frozen yet
        authorize(pol_null, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m", log_path=tmp_path / "l")


def test_policy_rejects_forbidden_purpose(tmp_path: Path) -> None:
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"schema": "dmgcd.access_policy/1", "splits": {"fold_B": {"allowed_purposes": ["calibration"]}}}),
                 encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        load_policy(p)


def test_repo_policy_loads_and_is_locked() -> None:
    pol = load_policy(ROOT / "configs" / "v2" / "access_policy.json")
    assert set(pol["splits"]) >= {"fold_B", "holdout_primary"}
    for spec in pol["splits"].values():
        assert spec["max_reads_per_model"] == 1


def _load_tool(name: str):
    path = ROOT / "tools" / "research_v2" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rv2_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_composition_and_folds_cli_end_to_end(tmp_path: Path) -> None:
    tifffile = pytest.importorskip("tifffile")
    tdir = tmp_path / "target"
    tdir.mkdir()
    for ev in R_CORE:
        m = np.zeros((64, 64), dtype=np.uint8)
        m[2:10, 2:10] = 1
        m[20:30, 20:30] = 2
        m[40:50, 40:50] = 3
        tifffile.imwrite(str(tdir / f"{ev}_00000001_building_damage.tif"), m)
    comp = _load_tool("event_composition")
    assert comp.main(["--targets", str(tdir), "--out", str(tmp_path / "comp")]) == 0
    rows = (tmp_path / "comp" / "composition.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 12 and rows[1].endswith(",1,1,components_1024")
    folds = _load_tool("make_folds_v2")
    code = folds.main(["--composition", str(tmp_path / "comp" / "composition.csv"), "--out", str(tmp_path / "f"),
                       "--min-components", "1"])
    assert code == 0
    rec = json.loads((tmp_path / "f" / "folds_v2.json").read_text(encoding="utf-8"))
    assert len(rec["A"]) == 3 and len(rec["B"]) == 3 and rec["n_valid_partitions"] > 0
    bad = tdir / "x_00000002_building_damage.tif"
    tifffile.imwrite(str(bad), np.full((8, 8), 9, dtype=np.uint8))
    assert comp.main(["--targets", str(tdir), "--out", str(tmp_path / "comp2")]) == 3


def test_access_lock_fail_closed_close_purpose_and_truncated_log(tmp_path: Path) -> None:
    from dmgcd.access_lock import close_purpose

    man = tmp_path / "m.json"
    man.write_text("{}", encoding="utf-8")
    pol = _policy(tmp_path, file_sha256(man))
    pol["unprotected_splits"] = ["dev_iid"]
    log = tmp_path / "access.jsonl"
    with pytest.raises(DataLeakError):           # typo / unknown split name
        authorize(pol, split="fold_b", purpose="h1_decision", phase="campaign2", model_hash="m", log_path=log)
    authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m1", log_path=log, manifest_path=man)
    close_purpose(pol, split="fold_B", purpose="h1_decision", log_path=log, reason="H1 decided: INCONCLUSIVE")
    with pytest.raises(DataLeakError):           # a new model cannot re-open a closed decision
        authorize(pol, split="fold_B", purpose="h1_decision", phase="campaign2", model_hash="m2", log_path=log, manifest_path=man)
    with log.open("a", encoding="utf-8") as fh:
        fh.write('{"split": "fold_B", "purp')    # killed mid-write
    assert len(read_log(log)) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text('nonsense\n{"a": 1}\n', encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        read_log(bad)
