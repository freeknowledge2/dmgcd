"""CPU tests of the equal-compute planner (tools/research_v2/plan_steps_v2.py) on a synthetic X00 summary."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "research_v2"))
sys.path.insert(0, str(ROOT / "src"))
from plan_steps_v2 import plan  # noqa: E402

from dmgcd.errors import ConfigMismatchError, DataIntegrityError  # noqa: E402
from dmgcd.v2.x00_schema import SCHEMA, smoke_record, validate_summary  # noqa: E402


def _rows(sps: list[float], eval_s: float, n_tiles: int, save_s: float, start_s: float) -> list[dict]:
    """Budget-log rows in the trainer's format: session start, one warm-up window, steady windows, evals, saves."""
    rows: list[dict] = [{"event": "session_start", "session_wall_s": start_s}, {"event": "train_window", "samples_per_s_global": sps[0] / 3,
                                                                                 "data_wait_frac": 0.3}]
    rows += [{"event": "train_window", "samples_per_s_global": v, "data_wait_frac": 0.05} for v in sps]
    rows += [{"event": "eval", "eval_s": eval_s, "n_val_tiles": n_tiles}, {"event": "checkpoint", "save_s": save_s, "bytes": 10}]
    return rows


def summary(sps: dict[str, list[float]] | None = None, n_a: int = 2000, n_t: int = 9000, eval_s: float = 12.0) -> dict:
    """X00 summary built by the producer's own :func:`smoke_record`, never a hand-written smoke dict."""
    sps = sps or {"bright_unet": [20.0, 21.0, 19.0], "dual_r34_unet": [24.0, 24.0], "damageformer": [8.0, 8.0]}
    mb = {"bright_unet": 8, "dual_r34_unet": 8, "damageformer": 4}
    return {"schema": SCHEMA, "fold_tiles": {"T": n_t, "A": n_a},
            "per_model": {m: {"micro_batch": mb[m], "grad_checkpoint": False, "smoke": smoke_record(_rows(v, eval_s, 64, 3.0, 60.0))}
                          for m, v in sps.items()}}


SUMMARY = summary()
WEIGHTS = {"dual_r34_unet": {"sha256": "a" * 64}, "damageformer": {"sha256": "704ceda3" + "b" * 56}}


def _check_plan(res: dict, quota: float) -> None:
    g = res["train_h_equal_G"]
    for v in res["models"].values():
        # same training time G for every arm (steps proportional to the planning throughput), budget never exceeded
        assert -1e-4 <= g - v["max_steps"] * 16 / v["samples_per_s_plan"] / 3600 < 16 / v["samples_per_s_plan"] / 3600 + 1e-4  # floor of one step
        assert v["predicted_quota_h"] <= quota + 1e-9
        assert v["n_evals_incl_final"] >= 1


def test_equal_training_time_and_equal_eval_points() -> None:
    res = plan(SUMMARY, WEIGHTS, quota_per_run_h=3.5, billing=2.0)
    _check_plan(res, 3.5)
    ms = {m: v["max_steps"] for m, v in res["models"].items()}
    assert ms["damageformer"] < ms["bright_unet"] < ms["dual_r34_unet"]
    # same number of evaluations per arm at the same fractions of G (equal-compute points); the last is last.pt
    assert len({v["n_evals_incl_final"] for v in res["models"].values()}) == 1 and res["n_evals_incl_final"] >= 1
    for v in res["models"].values():
        assert -(-v["max_steps"] // v["eval_every_steps"]) == res["n_evals_incl_final"]
    assert res["models"]["dual_r34_unet"]["encoder_weights_sha256"] == "a" * 64
    # the warm-up window after session_start is excluded; planning uses 0.95 x the slowest steady window
    assert SUMMARY["per_model"]["bright_unet"]["smoke"]["warmup_windows_excluded"] == 1
    assert abs(res["models"]["bright_unet"]["samples_per_s_plan"] - 0.95 * 19.0) < 1e-6


def test_full_fold_validation_scaled_from_subset() -> None:
    """AUD-02: a 64-tile subset taking 12 s costs >= 12/64 x n_A for the full fold A, with margin, per evaluation;
    a larger fold A buys fewer monitoring evaluations and less training time from the same budget."""
    small, large = plan(summary(n_a=500), WEIGHTS, 3.5, 2.0), plan(summary(n_a=8000), WEIGHTS, 3.5, 2.0)
    for res, n_a in ((small, 500), (large, 8000)):
        _check_plan(res, 3.5)
        assert res["models"]["bright_unet"]["eval_full_fold_A_s"] >= 12.0 / 64 * n_a
    assert large["train_h_equal_G"] < small["train_h_equal_G"]  # validation cost is paid from the same budget
    assert large["n_evals_incl_final"] <= small["n_evals_incl_final"]


def test_varied_throughputs_and_billing() -> None:
    for sps in ({"bright_unet": [5.0], "dual_r34_unet": [60.0], "damageformer": [1.5]},
                {"bright_unet": [100.0, 90.0], "dual_r34_unet": [80.0], "damageformer": [40.0]}):
        for billing in (1.0, 2.0):
            _check_plan(plan(summary(sps), WEIGHTS, 3.5, billing), 3.5)
    one, two = plan(SUMMARY, WEIGHTS, 3.5, 1.0), plan(SUMMARY, WEIGHTS, 3.5, 2.0)
    assert two["wall_h_per_run"] == 1.75 and two["train_h_equal_G"] < one["train_h_equal_G"]


def test_small_budget_and_missing_measurements_raise() -> None:
    with pytest.raises(ConfigMismatchError):
        plan(SUMMARY, WEIGHTS, quota_per_run_h=0.3, billing=2.0)  # 0.15 h wall does not cover start-up
    with pytest.raises(ConfigMismatchError):
        plan(summary(eval_s=900.0, n_a=8000), WEIGHTS, 3.5, 2.0)  # validation alone exceeds the run
    for broken in ("validation", "checkpoint_save_s", "session_starts_wall_s", "samples_per_s_global_steady"):
        s = copy.deepcopy(SUMMARY)
        s["per_model"]["damageformer"]["smoke"][broken] = []
        with pytest.raises(DataIntegrityError, match="never taken as zero"):
            validate_summary(s)
    old = copy.deepcopy(SUMMARY)
    old.pop("schema")
    with pytest.raises(DataIntegrityError, match="schema"):
        plan(old, WEIGHTS, 3.5, 2.0)
    nofold = copy.deepcopy(SUMMARY)
    nofold["fold_tiles"] = {"T": 9000}
    with pytest.raises(DataIntegrityError, match="fold_tiles"):
        plan(nofold, WEIGHTS, 3.5, 2.0)


def test_cli_refuses_non_pass_and_freezes_configs(tmp_path: Path) -> None:
    summ, wj = tmp_path / "x00_summary.json", tmp_path / "weights_fetch.json"
    summ.write_text(json.dumps(SUMMARY))
    wj.write_text(json.dumps({"files": [{"model": m, **v} for m, v in WEIGHTS.items()]}))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "dataset_lock.json").write_text('{"lock": 1}')
    (frozen / "access_policy_frozen.json").write_text('{"policy": 1}')

    def run(verdict: str, out: Path) -> int:
        rep = tmp_path / f"rep_{verdict}.json"
        rep.write_text(json.dumps({"stage": "X00", "verdict": verdict}))
        return subprocess.run([sys.executable, str(ROOT / "tools" / "research_v2" / "plan_steps_v2.py"), "--x00-report", str(rep),
                               "--x00-summary", str(summ), "--weights-json", str(wj), "--billing-mult", "2.0", "--x00-approved-by", "test",
                               "--frozen-dir", str(frozen), "--out", str(out)], env=env, capture_output=True, text=True, timeout=300).returncode

    assert run("FAIL", tmp_path / "f") == 3
    assert run("PASS", tmp_path / "p") == 0
    sys.path.insert(0, str(ROOT / "src"))
    from dmgcd.v2.train import load_config

    cfg = load_config(tmp_path / "p" / "X03_m2.yaml")
    assert cfg["micro_batch"] == 4 and cfg["encoder_weights_sha256"].startswith("704ceda3") and cfg["max_steps"] > 0
    assert yaml.safe_load((tmp_path / "p" / "X01_b_reduced.yaml").read_text())["crop"] == 640
    from dmgcd.io_utils import sha256_file

    assert cfg["dataset_lock_sha256"] == sha256_file(frozen / "dataset_lock.json")
    assert cfg["access_policy_sha256"] == sha256_file(frozen / "access_policy_frozen.json")


def test_integration_real_trainer_budget_log_to_plan(tmp_path: Path) -> None:
    """AUD-01: the planner consumes a summary built from a REAL trainer budget log (interrupt + resume as in X00),
    through the same smoke_record the X00 script uses; no hand-written smoke fields."""
    from test_train_v2 import _run, _setup

    cfg = _setup(tmp_path, max_steps=6, eval_every_steps=4, log_every_steps=1, val_max_tiles=2)
    run = tmp_path / "run"
    assert _run(cfg, run, "--debug-signal-at-step", "3").returncode == 0
    r = _run(cfg, run, "--resume", "auto")
    assert r.returncode == 0, r.stderr[-3000:]
    rows = [json.loads(x) for x in (run / "budget_log.jsonl").read_text(encoding="utf-8").splitlines()]
    rec = smoke_record(rows)
    assert rec["warmup_windows_excluded"] == 2 and len(rec["samples_per_s_global_steady"]) == 4
    assert [v["n_tiles"] for v in rec["validation"]] == [2, 2]  # step 4 and the final evaluation of last.pt at step 6
    assert len(rec["session_starts_wall_s"]) == 2 and rec["checkpoint_save_s"]
    assert rec["counters_last"]["optimizer_updates"] == 6
    summ = {"schema": SCHEMA, "fold_tiles": {"T": 9000, "A": 2000},
            "per_model": {m: {"micro_batch": 2, "grad_checkpoint": False, "smoke": rec} for m in ("bright_unet", "dual_r34_unet", "damageformer")}}
    validate_summary(summ)
    _check_plan(plan(summ, WEIGHTS, 3.5, 2.0), 3.5)
