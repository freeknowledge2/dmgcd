"""configs/stage_records/stage3-t4.yaml: the Stage 3 exit record is complete and consistent with the repo."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _load(rel: str) -> dict:
    return yaml.safe_load((REPO / rel).read_text(encoding="utf-8"))


def test_stage3_exit_conditions_all_pass() -> None:
    """Every Stage 3 exit condition is recorded as PASS and its numbers meet the plan thresholds."""
    ref = _load("configs/stage_records/stage3-t4.yaml")
    ec = ref["exit_condition"]
    assert set(ec) == {"overfit", "resume_cpu_bitwise", "resume_gpu", "full_run_seed0", "skipped_ratio"}
    assert all(v["status"] == "PASS" for v in ec.values())
    ov = ec["overfit"]
    assert ov["result"]["f1_loc"] > ov["thresholds"]["f1_loc"] == 0.9
    assert ov["result"]["f1_dmg"] > ov["thresholds"]["f1_dmg"] == 0.7
    sk = ec["skipped_ratio"]
    assert sk["threshold"] == 0.001 and all(r < sk["threshold"] for r in sk["result"].values())
    seed0 = ref["full_runs"]["runs"][ec["full_run_seed0"]["run"]]
    assert seed0["seed"] == 0 and seed0["status"] == "completed" and seed0["step"] == 25000


def test_stage3_runs_match_repo_references() -> None:
    """Runs use train_A.yaml, the verified tiles manifest, and the matrix jobs reused in Stage 4."""
    ref = _load("configs/stage_records/stage3-t4.yaml")
    runs = ref["full_runs"]["runs"]
    assert ref["full_runs"]["config"] == "configs/train_A.yaml"
    assert all(len(r["config_hash"]) == 64 and int(r["config_hash"], 16) >= 0 for r in runs.values())
    assert all(r["best"]["split"] == "val_iid" for r in runs.values())
    tiles = _load("configs/datasets/bright-tiles-512-v1.yaml")
    assert ref["full_runs"]["derived"]["manifest_sha256"] == tiles["sha256"]["manifest_tiles.parquet"]
    jobs = {j["name"]: j for j in _load("configs/matrix.yaml")["jobs"]}
    for name, run in runs.items():
        assert jobs[name]["config"] == ref["full_runs"]["config"] and jobs[name]["seed"] == run["seed"]


def test_stage2_throughput_waiver_is_justified() -> None:
    """The accepted Stage 2 deviation is approved and the loader still covers the measured training demand."""
    w = _load("configs/stage_records/stage3-t4.yaml")["stage2_throughput_waiver"]
    assert w["approved"] is True and w["threshold_tiles_s"] == 100
    assert w["required_tiles_s"] < w["measured_t4"]["loader_plus_gpu_aug_tiles_s"] < w["threshold_tiles_s"]
    assert w["observed_data_wait_frac"] < 0.01
