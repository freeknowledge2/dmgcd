"""CPU tests of the equal-compute planner (tools/research_v2/plan_steps_v2.py) on a synthetic X00 summary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "research_v2"))
from plan_steps_v2 import plan  # noqa: E402

SUMMARY = {"per_model": {
    "bright_unet": {"micro_batch": 8, "grad_checkpoint": False, "smoke": {"samples_per_s_global_steady": [20.0, 21.0, 19.0],
                    "validation_s_fold_A": [120.0], "checkpoint_save_s": [2.0]}},
    "dual_r34_unet": {"micro_batch": 8, "grad_checkpoint": False, "smoke": {"samples_per_s_global_steady": [24.0, 24.0],
                      "validation_s_fold_A": [100.0], "checkpoint_save_s": [2.5]}},
    "damageformer": {"micro_batch": 4, "grad_checkpoint": False, "smoke": {"samples_per_s_global_steady": [8.0, 8.0],
                     "validation_s_fold_A": [300.0], "checkpoint_save_s": [4.0]}}}}
WEIGHTS = {"dual_r34_unet": {"sha256": "a" * 64}, "damageformer": {"sha256": "704ceda3" + "b" * 56}}


def test_equal_training_time_and_common_cadence() -> None:
    res = plan(SUMMARY, WEIGHTS, quota_per_run_h=3.5, billing=2.0)
    g = res["train_h_equal_G"]
    for m, v in res["models"].items():
        # same training wall time G for every arm: steps proportional to throughput
        assert abs(v["max_steps"] * 16 / v["samples_per_s"] / 3600 - g) < 1e-3
        assert v["predicted_quota_h"] <= 3.5 + 1e-9
    assert res["models"]["damageformer"]["max_steps"] < res["models"]["bright_unet"]["max_steps"] < res["models"]["dual_r34_unet"]["max_steps"]
    assert res["eval_every_steps"] % 50 == 0 and res["models"]["damageformer"]["n_evals"] >= 3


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
