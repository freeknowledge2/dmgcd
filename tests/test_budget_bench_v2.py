"""CPU tests of the Phase 01 budget model and the microbenchmark dry run (``tools/research_v2``)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"rv2b_{name}", ROOT / "tools" / "research_v2" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_budget_model_formulas() -> None:
    bm = _tool("budget_model")
    sc = {"achieved_tflops": 10.0, "ddp_efficiency": 1.0, "session_overhead_h": 0.0, "reserve_frac": 0.0,
          "eval_overhead_frac": 0.0, "measured_factor": 1.0}
    c = bm.run_cost({"samples": 36000}, {"gflop": 1000.0}, sc)       # 10 samples/s -> 1 GPU-h
    assert c["train_gpu_h"] == pytest.approx(1.0) and c["wall_h_share"] == pytest.approx(0.5)
    d = bm.run_cost({"samples": 36000, "gpus": 2}, {"gflop": 1000.0}, sc)
    assert d["wall_h_share"] == pytest.approx(0.5) and d["physical_gpu_h"] == pytest.approx(1.0)
    m = bm.run_cost({"samples": 36000}, {"gflop": 1.0, "measured_img_s": 20.0}, sc)
    assert m["train_gpu_h"] == pytest.approx(0.5)                    # measured throughput wins over FLOPs


def test_budget_model_repo_config(tmp_path: Path) -> None:
    bm = _tool("budget_model")
    assert bm.main(["--config", str(ROOT / "configs" / "v2" / "budget_model.yaml"), "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "budget_model.json").read_text(encoding="utf-8"))
    cons, opt = res["scenarios"]["conservative"], res["scenarios"]["optimistic"]
    assert cons["campaign1"]["quota_h_1x"] > opt["campaign1"]["quota_h_1x"]
    assert cons["campaign1"]["quota_h_2x"] == pytest.approx(2 * cons["campaign1"]["quota_h_1x"])
    cal = res["calibration_check"]["a_r34_512"]
    assert cal["predicted_img_s_conservative"] == pytest.approx(cal["measured_img_s"], rel=0.02)


def test_microbench_cpu_dry_run(tmp_path: Path) -> None:
    mb = _tool("microbench_t4")
    code = mb.main(["--model", "bright_unet", "--crop", "32", "--batch", "1", "--iters", "1", "--warmup", "1",
                    "--device", "cpu", "--out", str(tmp_path)])
    assert code == 0
    res = json.loads((tmp_path / "microbench_bright_unet_32_bs1.json").read_text(encoding="utf-8"))
    assert res["precision"] == "fp32_cpu_dry_run" and res["samples_per_s"] > 0
    import torch

    if not torch.cuda.is_available():
        assert mb.main(["--model", "a_r34", "--device", "cuda", "--out", str(tmp_path)]) == 2   # EnvironmentPreconditionError


def test_microbench_ddp_gloo_dry_run(tmp_path: Path) -> None:
    """DDP mode of the microbenchmark runs under torchrun with gloo on CPU (functional check, not a timing)."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
           str(root / "tools" / "research_v2" / "microbench_t4.py"), "--model", "bright_unet", "--crop", "32", "--batch", "1",
           "--iters", "2", "--warmup", "1", "--device", "cpu", "--official-loss", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((tmp_path / "microbench_bright_unet_32_bs1_ddp2.json").read_text(encoding="utf-8"))
    assert res["world_size"] == 2 and res["backend"] == "gloo" and len(res["ranks"]) == 2
    assert res["precision"] == "fp32_cpu_dry_run" and res["loss"] == "ce_plus_0.75_lovasz"


def test_loader_bench_and_rcore_config(tmp_path: Path) -> None:
    """Loader benchmark runs on synthetic tiles; the B-REDUCED config loads, filters to R-core and passes the licence check."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bright_raw_synth import make_bright_raw
    from dmgcd.licenses import validate_track
    from dmgcd.v2.data import event_of, read_id_list
    from dmgcd.v2.train_b0 import _check_event_sources, _filter_ids, load_config

    ids = make_bright_raw(tmp_path / "b", {"turkey-earthquake": 2}, size=96)
    (tmp_path / "l.txt").write_text("\n".join(ids), encoding="utf-8")
    lb = _tool("loader_bench")
    assert lb.main(["--data-root", str(tmp_path / "b"), "--split-list", str(tmp_path / "l.txt"), "--workers", "0", "2",
                    "--n", "8", "--batch", "2", "--crop", "64", "--out", str(tmp_path / "o")]) == 0
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "v2" / "b_reduced_rcore.yaml")
    validate_track(cfg["track"], cfg["sources"])
    train = _filter_ids(read_id_list(root / cfg["train_list"]), cfg["include_events"])
    val = _filter_ids(read_id_list(root / cfg["val_list"]), cfg["include_events"])
    assert (len(train), len(val)) == (2332, 366)
    assert not {event_of(i) for i in train} & {"ukraine-conflict", "mexico-hurricane", "myanmar-hurricane"}
    _check_event_sources(cfg, train)
