"""AUD-08: stage-report provenance in tools/kaggle/v2/stage_lib.py (run id, newest report wins, one chain, frozen
protocol files equal from K02 on). The same rules on the local side (kaggle_v2.ps1 Assert-Gate) are tested in
tests/test_kaggle_v2_ps1.py."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kaggle" / "v2"))

from stage_lib import REPORT_SCHEMA, Stage, StageBlocked  # noqa: E402


def _report(inputs: Path, name: str, tag: str, ok: bool = True, *, chain: bool = True) -> dict:
    st = Stage(name, inputs / f"{name.lower()}-{tag}", ROOT)
    if chain and name != "K00":
        st.require_previous(search_root=inputs)
    st.check("work", ok)
    st.finish()
    time.sleep(0.01)  # 'finished' has millisecond resolution
    return json.loads((st.out / "stage_report.json").read_text(encoding="utf-8"))


def _require(inputs: Path, name: str, tmp: Path) -> dict:
    return Stage(name, tmp / f"probe-{name}", ROOT).require_previous(search_root=inputs)


def test_report_carries_run_id_session_and_code_tree(tmp_path: Path) -> None:
    rep = _report(tmp_path / "in", "K00", "a")
    assert rep["schema"] == REPORT_SCHEMA and len(rep["run_id"]) == 32 and "hostname" in rep["session"]
    assert len(rep["code"]["tree_sha256"]) == 64 and rep["code"]["sha256"]["configs/v2/fold_assignment_prereg.json"]


def test_newer_fail_outranks_older_pass(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    _report(inputs, "K00", "old", ok=True)
    _report(inputs, "K00", "new", ok=False)
    with pytest.raises(StageBlocked, match="older PASS does not count"):
        _require(inputs, "K01", tmp_path)


def test_newest_pass_accepted_and_recorded(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    _report(inputs, "K00", "old", ok=False)
    k00 = _report(inputs, "K00", "new", ok=True)
    found = _require(inputs, "K01", tmp_path)
    assert found["K00"]["run_id"] == k00["run_id"]


def test_reports_from_different_chains_refused(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    _report(inputs, "K00", "a")
    k01 = _report(inputs, "K01", "a")  # made from K00 run a
    _report(inputs, "K00", "b")         # a later K00 PASS (run b) appears among the inputs
    assert k01["facts"]["previous_stages"]["K00"]["run_id"]
    with pytest.raises(StageBlocked, match="different chains"):
        _require(inputs, "K02", tmp_path)


def test_old_schema_report_refused(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    d = inputs / "legacy"
    d.mkdir(parents=True)
    (d / "stage_report.json").write_text(json.dumps({"schema": "dmgcd.kaggle_stage_report/1", "stage": "K00", "verdict": "PASS",
                                                     "finished": "2026-12-17T10:00:00+00:00"}))
    with pytest.raises(StageBlocked, match="run_id"):
        _require(inputs, "K01", tmp_path)


def test_frozen_protocol_files_must_match_from_k02(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    for s in ("K00", "K01", "K02"):
        _report(inputs, s, "a")
    assert set(_require(inputs, "K03", tmp_path)) == {"K00", "K01", "K02"}
    k02 = next(inputs.glob("k02-a")) / "stage_report.json"
    rep = json.loads(k02.read_text())
    rep["code"]["sha256"]["configs/v2/fold_assignment_prereg.json"] = "0" * 64  # draw made under another pre-registration
    rep["code"]["commit"] = "other"
    k02.write_text(json.dumps(rep))
    with pytest.raises(StageBlocked, match="frozen-protocol files"):
        _require(inputs, "K03", tmp_path)
    rep["code"]["sha256"]["configs/v2/fold_assignment_prereg.json"] = json.loads(
        (next(inputs.glob("k01-a")) / "stage_report.json").read_text())["code"]["sha256"]["configs/v2/fold_assignment_prereg.json"]
    k02.write_text(json.dumps(rep))
    assert _require(inputs, "K03", tmp_path)["K02"]["code"]["commit"] == "other"  # a different commit alone is allowed
