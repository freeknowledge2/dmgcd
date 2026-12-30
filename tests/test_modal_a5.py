"""Amendment A5 (Modal 1x A100-40GB): X00 single-GPU profile, measured container start in the planner, static
guarantees of the Modal app (exact GPU string, no retries, ephemeral entrypoints, ledger on every paid call)."""

from __future__ import annotations

import ast
import importlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools" / "kaggle" / "v2"))

from test_plan_steps_v2 import summary  # noqa: E402

from dmgcd.v2.x00_schema import equal_compute_plan  # noqa: E402


def _x00(monkeypatch: pytest.MonkeyPatch, profile: str):  # noqa: ANN202
    monkeypatch.setenv("DMGCD_X00_PROFILE", profile)
    monkeypatch.delenv("DMGCD_X00_BILLING_MULT", raising=False)
    monkeypatch.delenv("DMGCD_X00_DRYRUN_CPU", raising=False)
    sys.modules.pop("x00_gpu", None)
    return importlib.import_module("x00_gpu")


def test_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    k = _x00(monkeypatch, "kaggle_t4x2")
    assert (k.WORLD, k.PER_RANK, k.BILLING) == (2, 8, 2.0)
    m = _x00(monkeypatch, "modal_a100_40gb")
    assert (m.WORLD, m.PER_RANK, m.BILLING) == (1, 16, 1.0) and m.WORLD * m.PER_RANK == 16
    proj = m.campaign_projection(summary())
    plan = proj["modal_usd_per_arm"]
    assert "error" not in plan and plan["billing_mult"] == 1.0 and plan["margins"]["container_startup_s"] == m.MODAL_STARTUP_S
    assert plan["wall_h_per_run"] == pytest.approx(m.MODAL_RUN_USD / proj["rate_usd_per_h"], abs=1e-4)
    monkeypatch.setenv("DMGCD_X00_PROFILE", "nope")
    sys.modules.pop("x00_gpu", None)
    with pytest.raises(SystemExit):
        importlib.import_module("x00_gpu")
    monkeypatch.setenv("DMGCD_X00_PROFILE", "kaggle_t4x2")
    sys.modules.pop("x00_gpu", None)


def test_measured_startup_changes_training_time_one_for_one() -> None:
    s = summary()
    a = equal_compute_plan(s, 1.2, 1.0, startup_s=100.0)
    b = equal_compute_plan(s, 1.2, 1.0, startup_s=400.0)
    assert a["train_h_equal_G"] - b["train_h_equal_G"] == pytest.approx(300 / 3600, abs=2e-4)


def test_modal_app_static_guarantees() -> None:
    src = (ROOT / "tools" / "modal" / "app_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") in ("function", "local_entrypoint"):
                    fns[node.name] = (d.func.attr, {k.arg: k.value for k in d.keywords})
    remote = {n: kw for n, (kind, kw) in fns.items() if kind == "function"}
    assert remote and all(isinstance(kw.get("retries"), ast.Constant) and kw["retries"].value == 0 for kw in remote.values())
    assert 'GPU = "A100-40GB"' in src and 'gpu="A100"' not in src
    gpu_fns = [n for n, kw in remote.items() if "gpu" in kw]
    assert sorted(gpu_fns) == ["train_remote", "x00_remote"]
    for n in ("prepare", "x00", "train"):  # every paid entrypoint books the ledger first
        body = ast.get_source_segment(src, next(x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == n))
        assert "_paid(ledger" in body, n
    assert "modal deploy" not in src and ".deploy(" not in src
