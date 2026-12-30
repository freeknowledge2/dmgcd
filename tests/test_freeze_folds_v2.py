"""CPU tests of the fold pre-registration gate and the single frozen draw (tools/research_v2/freeze_folds_v2.py)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bright_synth import make_synth_bright
from dmgcd.io_utils import sha256_file
from test_prepare_bright_v2 import _events, _run as _prepare

ROOT = Path(__file__).resolve().parents[1]


def _repo_copy(tmp: Path, *, approve: bool, doc_over: dict | None = None, keep_exclusions: bool = False,
               **rule_over: object) -> Path:
    """Minimal repo tree (prereg, fold code, amendments) so the approval and sha checks run on a test rule."""
    root = tmp / "repo"
    (root / "configs" / "v2").mkdir(parents=True)
    (root / "src" / "dmgcd").mkdir(parents=True)
    (root / "docs" / "research_v2").mkdir(parents=True)
    shutil.copy(ROOT / "src" / "dmgcd" / "folds_v2.py", root / "src" / "dmgcd" / "folds_v2.py")
    (root / "docs" / "research_v2" / "PROTOCOL_AMENDMENTS_A1_A3.md").write_text("# test amendments\n", encoding="utf-8")
    doc = json.loads((ROOT / "configs" / "v2" / "fold_assignment_prereg.json").read_text(encoding="utf-8"))
    doc["status"] = "PENDING_OWNER_APPROVAL"  # the test approves its own copy below (the repository copy is untouched)
    doc["approval"] = {"approved_by": None, "approved_at": None, "core_sha256": None, "amendments_sha256": None}
    doc.pop("approval_history", None)
    doc["rule"].update(rule_over)
    if not keep_exclusions:  # the small synthetic grids contain near-duplicates; most tests check other gates
        doc.pop("pre_draw_exclusions", None)
    for k, v in (doc_over or {}).items():
        if v is None:
            doc.pop(k, None)
        else:
            doc[k] = v
    p = root / "configs" / "v2" / "fold_assignment_prereg.json"
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if approve:
        r = _tool("approve_prereg.py", "--approver", "test-owner", "--prereg", str(p), "--out", str(tmp / "approve"))
        assert r.returncode == 0, r.stderr[-2000:]
    return p


def _tool(name: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, str(ROOT / "tools" / "research_v2" / name), *args], capture_output=True, text=True,
                          env=env, timeout=600, cwd=ROOT)


@pytest.fixture(scope="module")
def k01(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("k01")
    sb = make_synth_bright(tmp / "src", _events(), seed=4)
    out = tmp / "bright_v2"
    r = _prepare(sb.config_path, out, "--extract", zip_dir=sb.zip_dir)
    assert r.returncode == 0, r.stderr[-3000:]
    rep = tmp / "stage_report.json"
    rep.write_text(json.dumps({"stage": "K01", "verdict": "PASS", "manifest_sha256": sha256_file(out / "DATASET_MANIFEST.json")}))
    return out, rep


def _freeze(prereg: Path, data: Path, rep: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return _tool("freeze_folds_v2.py", "--data-root", str(data), "--k01-report", str(rep), "--out", str(out), "--prereg", str(prereg))


def test_unapproved_prereg_blocks_draw(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    p = _repo_copy(tmp_path, approve=False, min_components=1)
    r = _freeze(p, *k01, tmp_path / "out")
    assert r.returncode == 3 and not (tmp_path / "out" / "fold_B.txt").exists(), r.stderr[-2000:]


def test_edit_after_approval_blocks_draw(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    p = _repo_copy(tmp_path, approve=True, min_components=1)
    doc = json.loads(p.read_text())
    doc["seed"] = doc["rule"]["seed"] = 1  # a re-draw attempt through a new seed
    p.write_text(json.dumps(doc))
    assert _freeze(p, *k01, tmp_path / "out").returncode == 3
    p2 = _repo_copy(tmp_path / "b", approve=True, min_components=1)
    (p2.parents[2] / "docs" / "research_v2" / "PROTOCOL_AMENDMENTS_A1_A3.md").write_text("# changed\n")
    assert _freeze(p2, *k01, tmp_path / "out2").returncode == 3


def test_k01_not_pass_blocks_draw(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    p = _repo_copy(tmp_path, approve=True, min_components=1)
    bad = tmp_path / "k01_fail.json"
    bad.write_text(json.dumps({**json.loads(k01[1].read_text()), "verdict": "FAIL"}))
    assert _freeze(p, k01[0], bad, tmp_path / "out").returncode == 3


def test_single_draw_frozen_and_lock_usable(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    p = _repo_copy(tmp_path, approve=True, min_components=1)
    out = tmp_path / "folds"
    r = _freeze(p, *k01, out)
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((out / "folds_v2_frozen.json").read_text())
    assert rec["status"] == "FROZEN" and rec["post_draw_checks"]["disjoint_events"] and "libya-flood" in rec["T"]
    lists = {f: (out / f"fold_{f}.txt").read_text().split() for f in "TAB"}
    assert sum(map(len, lists.values())) == 22 and not set(lists["A"]) & set(lists["B"])
    lock = json.loads((out / "dataset_lock.json").read_text())
    assert sorted(e["role"] for e in lock["lists"].values()) == ["decision", "selection", "train"]
    pol = json.loads((out / "access_policy_frozen.json").read_text())
    assert pol["protected_events"]["fold_B"] == sorted(rec["B"])
    rep = json.loads((out / "report.json").read_text())
    assert "fold_B_sealed_stats_sha256" in rep["details"] and "B" not in rep["details"]["stats_TA"]
    again = _freeze(p, *k01, out)
    assert again.returncode == 3  # never replaced
    assert "reproduced identically" in json.loads((out / "report.json").read_text())["message"]
    # the same inputs in a fresh directory reproduce the draw bit for bit
    r2 = _freeze(p, *k01, tmp_path / "folds2")
    assert r2.returncode == 0
    assert (tmp_path / "folds2" / "fold_B.txt").read_bytes() == (out / "fold_B.txt").read_bytes()


def test_zero_valid_partitions_stops(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    p = _repo_copy(tmp_path, approve=True, min_components=10_000)
    r = _freeze(p, *k01, tmp_path / "out")
    assert r.returncode == 3 and not (tmp_path / "out" / "fold_T.txt").exists(), r.stderr[-2000:]


def test_cross_fold_near_duplicate_fails_without_redraw(tmp_path: Path) -> None:
    import numpy as np

    same = np.random.default_rng(0).integers(0, 256, (3, 64, 64), dtype=np.uint8)

    def mutate(kind: str, raw_id: str, item: dict) -> None:  # noqa: ANN001 - synth hook
        if kind == "pre" and raw_id.endswith("_00000001"):
            item["arr"] = same  # the same scene in every event -> some pair necessarily crosses folds

    sb = make_synth_bright(tmp_path / "src", _events(), seed=5, mutate=mutate)
    data = tmp_path / "bright_v2"
    assert _prepare(sb.config_path, data, "--extract", zip_dir=sb.zip_dir).returncode == 0
    man = json.loads((data / "DATASET_MANIFEST.json").read_text())
    identical = [d for d in man["validation"]["cross_event_near_duplicates"] if d[0].endswith("_00000001") and d[1].endswith("_00000001")]
    assert len(identical) == 55 and all(d[2] == 0.0 for d in identical)  # C(11, 2) confirmed pairs
    rep = tmp_path / "k01.json"
    rep.write_text(json.dumps({"verdict": "PASS", "manifest_sha256": sha256_file(data / "DATASET_MANIFEST.json")}))
    p = _repo_copy(tmp_path, approve=True, doc_over={"pre_draw_exclusions": None}, min_components=1)
    r = _freeze(p, data, rep, tmp_path / "out")
    assert r.returncode == 3, r.stderr[-2000:]
    rec = json.loads((tmp_path / "out" / "folds_v2_frozen.json").read_text())
    assert rec["status"] == "FAILED_POST_DRAW_CHECKS" and not (tmp_path / "out" / "dataset_lock.json").exists()
    assert _freeze(p, data, rep, tmp_path / "out").returncode == 3  # the failed draw is kept, never re-drawn


def test_reapproval_keeps_the_draw_gate_open(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    """approve -> reapprove (with a reason) -> the approval check still passes (approval_history is bookkeeping)."""
    p = _repo_copy(tmp_path, approve=True, min_components=1)
    r = _tool("approve_prereg.py", "--approver", "test-owner", "--prereg", str(p), "--reapprove", "--reason", "typo in note",
              "--out", str(tmp_path / "reapprove"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(json.loads(p.read_text())["approval_history"]) == 1
    assert _freeze(p, *k01, tmp_path / "out").returncode == 0


def test_committed_frozen_draw_blocks_new_draw(tmp_path: Path, k01: tuple[Path, Path]) -> None:
    """After the first K02 the frozen draw is committed (configs/v2/frozen/); a fresh session with an empty output
    directory must not draw again."""
    p = _repo_copy(tmp_path, approve=True, min_components=1)
    first = tmp_path / "first"
    assert _freeze(p, *k01, first).returncode == 0
    frozen = p.parents[2] / "configs" / "v2" / "frozen"
    frozen.mkdir(parents=True)
    shutil.copy(first / "folds_v2_frozen.json", frozen / "folds_v2_frozen.json")
    r = _freeze(p, *k01, tmp_path / "fresh")
    assert r.returncode == 3 and not (tmp_path / "fresh" / "dataset_lock.json").exists(), r.stderr[-2000:]
    assert "never replaced" in json.loads((tmp_path / "fresh" / "report.json").read_text())["message"]


def test_pre_draw_exclusion_of_near_duplicates_lets_the_draw_pass(tmp_path: Path) -> None:
    """Owner decision 2026-12-30 (K01 found 5 confirmed cross-event pairs): both tiles of every confirmed pair leave
    R-core before the draw; the composition is recomputed from the remaining tiles and the post-draw check passes."""
    import numpy as np

    same = np.random.default_rng(0).integers(0, 256, (3, 64, 64), dtype=np.uint8)

    def mutate(kind: str, raw_id: str, item: dict) -> None:  # noqa: ANN001 - synth hook
        if kind == "pre" and raw_id.endswith("_00000001"):
            item["arr"] = same

    from bright_synth import EventSpec
    from test_prepare_bright_v2 import HAZ

    events = {e: EventSpec(HAZ[e], 3, 2, origin=(400000.0 + 20000.0 * i, 5000000.0)) for i, e in enumerate(sorted(HAZ))}
    sb = make_synth_bright(tmp_path / "src", events, seed=5, mutate=mutate)
    data = tmp_path / "bright_v2"
    assert _prepare(sb.config_path, data, "--extract", zip_dir=sb.zip_dir).returncode == 0
    man = json.loads((data / "DATASET_MANIFEST.json").read_text())
    n_ex = len({t for d in man["validation"]["cross_event_near_duplicates"] for t in d[:2]})
    rep = tmp_path / "k01.json"
    rep.write_text(json.dumps({"verdict": "PASS", "manifest_sha256": sha256_file(data / "DATASET_MANIFEST.json")}))
    p = _repo_copy(tmp_path, approve=True, keep_exclusions=True, min_components=1)  # as in the repository prereg
    assert json.loads(p.read_text())["pre_draw_exclusions"]["source"] == "validation.cross_event_near_duplicates"
    r = _freeze(p, data, rep, tmp_path / "out")
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "out" / "folds_v2_frozen.json").read_text())
    ex = rec["pre_draw_exclusions"]
    assert rec["status"] == "FROZEN" and ex["n_tiles"] == n_ex >= 11
    assert {f"{e}_00000001" for e in HAZ} <= set(ex["tile_ids"])
    assert rec["post_draw_checks"]["cross_fold_near_duplicates"] == []
    listed = [t for f in ("T", "A", "B") for t in (tmp_path / "out" / f"fold_{f}.txt").read_text().split()]
    assert len(listed) == len(man["tiles"]) - n_ex and not set(listed) & set(ex["tile_ids"])
    eff = (tmp_path / "out" / "composition_effective.csv").read_text()
    assert ex["composition_effective_sha256"] == sha256_file(tmp_path / "out" / "composition_effective.csv") and f"minus {n_ex}" in eff
    bad = _repo_copy(tmp_path / "bad", approve=True, doc_over={"pre_draw_exclusions": {"source": "labels", "tiles": "both_of_each_pair"}},
                     keep_exclusions=True, min_components=1)
    assert _freeze(bad, data, rep, tmp_path / "out_bad").returncode == 6  # unsupported source: ConfigMismatchError
