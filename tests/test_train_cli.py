"""train.py CLI: exit codes of the preflight, derived quantities, base: configs, resume guards."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dmgcd.config import deep_merge
from dmgcd.train import main
from train_helpers import BASE_CFG, report, train_args, write_train_config


def test_bldg_prior_exact_and_not_recomputed(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=4)
    run = tmp_path / "run"
    assert main(train_args(cfg, run, "--stop-after", "2")) == 0
    df = pd.read_parquet(synth_tiles / "manifest_tiles.parquet")
    tr = df[df["split"] == "train"]
    s = {c: float(tr[c].to_numpy(dtype=np.float64).sum()) for c in ("px_0", "px_1", "px_2", "px_3")}
    expected = (s["px_1"] + s["px_2"] + s["px_3"]) / (s["px_0"] + s["px_1"] + s["px_2"] + s["px_3"])
    derived = json.loads((run / "derived.json").read_text(encoding="utf-8"))
    assert derived["bldg_prior"] == expected
    assert len(derived["class_weights"]) == 3 and (run / "class_weights.json").is_file()
    marker = {**derived, "computed_at": "MARKER"}
    (run / "derived.json").write_text(json.dumps(marker), encoding="utf-8")
    assert main(train_args(cfg, run, "--resume", "auto")) == 0
    assert json.loads((run / "derived.json").read_text(encoding="utf-8"))["computed_at"] == "MARKER"


def test_derived_manifest_mismatch_on_resume(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=4)
    run = tmp_path / "run"
    assert main(train_args(cfg, run, "--stop-after", "1")) == 0
    d = json.loads((run / "derived.json").read_text(encoding="utf-8"))
    (run / "derived.json").write_text(json.dumps({**d, "manifest_sha256": "0" * 64}), encoding="utf-8")
    assert main(train_args(cfg, run, "--resume", "auto")) == 6
    assert report(run)["error_type"] == "ResumeError"


@pytest.mark.parametrize("key", ["bldg_prior", "class_weights"])
def test_derived_key_in_yaml_is_config_error(synth_tiles: Path, tmp_path: Path, key: str) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, **{key: 0.1 if key == "bldg_prior" else [1, 1, 1]})
    assert main(train_args(cfg, tmp_path / "run")) == 6
    assert "pochodna" in report(tmp_path / "run")["message"]


def test_semantic_change_blocks_resume(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=4)
    run = tmp_path / "run"
    assert main(train_args(cfg, run, "--stop-after", "1")) == 0
    changed = write_train_config(tmp_path, synth_tiles, name="changed.yaml", max_iters=4, w_dmg=2.0)
    assert main(train_args(changed, run, "--resume", "auto")) == 6
    assert report(run)["error_type"] == "ConfigMismatchError"
    nonsemantic = write_train_config(tmp_path, synth_tiles, name="logevery.yaml", max_iters=4, log_every=1)
    assert main(train_args(nonsemantic, run, "--resume", "auto", "--stop-after", "1")) == 0
    assert main(train_args(changed, run, "--resume", "auto", "--allow-config-change", "--stop-after", "1")) == 0
    assert (run / "config_diff.json").is_file()


def test_commercial_track_with_bright_is_license_error(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, track="commercial")
    assert main(train_args(cfg, tmp_path / "run")) == 4


def test_pretrained_requires_weights_source(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, pretrained=True, encoder="resnet34")
    assert main(train_args(cfg, tmp_path / "run")) == 4
    msg = report(tmp_path / "run")["message"]
    assert "resnet34" in msg and "timm_imagenet_weights" in msg
    cfg2 = write_train_config(tmp_path, synth_tiles, name="r18.yaml", pretrained=True, encoder="resnet18", sources=["bright:@rcore", "timm_imagenet_weights"])
    assert main(train_args(cfg2, tmp_path / "run2")) == 4  # resnet18 is not in timm_models of the registry entry


def test_preflight_device_and_splits(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles)
    args = ["--config", str(cfg), "--run-dir", str(tmp_path / "r1"), "--seed", "0", "--device", "cpu"]
    assert main(args) == 2
    bad = write_train_config(tmp_path, synth_tiles, name="ood.yaml", splits={"train": ["train"], "val": ["ood_test"]})
    assert main(train_args(bad, tmp_path / "r2")) == 6


def test_override_whitelist(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles)
    assert main(train_args(cfg, tmp_path / "r1", "--override", "w_loc=2")) == 6
    assert main(train_args(cfg, tmp_path / "r2", "--override", "max_iters=2", "--override", "batch_size=2")) == 0
    resolved = yaml.safe_load((tmp_path / "r2" / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["max_iters"] == 2 and resolved["batch_size"] == 2


def test_existing_run_dir_needs_resume_flag(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=2)
    run = tmp_path / "run"
    assert main(train_args(cfg, run, "--stop-after", "1")) == 0
    assert main(train_args(cfg, run)) == 6


def test_base_config_resolved(synth_tiles: Path, tmp_path: Path) -> None:
    parent = write_train_config(tmp_path, synth_tiles, name="parent.yaml", max_iters=2)
    child = {"base": "parent.yaml", "w_dmg": 0.5, "splits": {"val": ["test_iid"]}}
    (tmp_path / "child.yaml").write_text(yaml.safe_dump(child), encoding="utf-8")
    run = tmp_path / "run"
    assert main(train_args(tmp_path / "child.yaml", run)) == 0
    manual = deep_merge(yaml.safe_load(parent.read_text(encoding="utf-8")), {k: v for k, v in child.items() if k != "base"})
    resolved = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert manual["splits"] == {"train": ["train"], "val": ["test_iid"]}
    for k, v in manual.items():
        assert resolved[k] == v, k
    assert resolved["seed"] == 0 and resolved["mode"] == "full"
    rep = json.loads((run / "final_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "completed" and rep["best_split"] == "test_iid"
    prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    assert prov["commercial_ok"] is False and prov["track"] == "research"


def test_resume_from_input(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=3)
    src = tmp_path / "src"
    assert main(train_args(cfg, src, "--stop-after", "2")) == 0
    dst = tmp_path / "dst"
    assert main(train_args(cfg, dst, "--resume-from-input", str(src))) == 0
    assert json.loads((dst / "run_state.json").read_text(encoding="utf-8"))["status"] == "completed"
    assert json.loads((dst / "final_report.json").read_text(encoding="utf-8"))["step"] == 3


def test_base_cfg_matches_train_a_keys(repo_root: Path) -> None:
    train_a = yaml.safe_load((repo_root / "configs" / "train_A.yaml").read_text(encoding="utf-8"))
    assert set(BASE_CFG) <= set(train_a)
    assert "bldg_prior" not in train_a and "class_weights" not in train_a


def test_short_modes_shorten_warmup(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, warmup_iters=500)
    run = tmp_path / "run"
    assert main(train_args(cfg, run, "--overfit", "--max-iters", "20")) in (0, 8)
    resolved = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["warmup_iters"] == 2 and resolved["max_iters"] == 20 and resolved["mode"] == "overfit"
    lrs = [json.loads(x)["lr"] for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(x)["type"] == "train"]
    assert lrs and max(lrs[0]) > 1e-5  # past the warm-up after 5 iterations


@pytest.mark.skipif(os.name == "nt", reason="process-group SIGTERM semantics (Kaggle / timeout) are POSIX")
def test_group_sigterm_with_workers_is_graceful(synth_tiles: Path, tmp_path: Path, python: str, subprocess_env: dict[str, str]) -> None:
    import signal
    import subprocess
    import time

    cfg = write_train_config(tmp_path, synth_tiles, max_iters=100000, log_every=1)
    run = tmp_path / "run"
    args = [python, "-m", "dmgcd.train", "--config", str(cfg), "--run-dir", str(run), "--seed", "0", "--device", "cpu", "--cpu-debug", "--num-workers", "2"]
    proc = subprocess.Popen(args, env=subprocess_env, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        end = time.monotonic() + 240
        while not ((run / "metrics.jsonl").is_file() and (run / "metrics.jsonl").read_text(encoding="utf-8").count("\n") >= 3):
            assert proc.poll() is None and time.monotonic() < end, "training did not start"
            time.sleep(0.2)
        os.killpg(proc.pid, signal.SIGTERM)  # like Kaggle at session end: main process AND workers
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out[-3000:]
    state = json.loads((run / "run_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "interrupted" and (run / "last.pt").is_file()
