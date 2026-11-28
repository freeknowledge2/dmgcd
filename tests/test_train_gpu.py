"""GPU checks (marker gpu; run on Kaggle T4): AMP step dtypes, GPU resume continuity, overfit gate (slow)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dmgcd.losses import DamageLoss
from dmgcd.models.registry import build_model
from dmgcd.train import main
from train_helpers import REPO_ROOT, write_train_config

pytestmark = pytest.mark.gpu


def _gpu_args(cfg: Path, run: Path, *extra: str) -> list[str]:
    return ["--config", str(cfg), "--run-dir", str(run), "--seed", "0", "--device", "cuda:0", "--num-workers", "0", *extra]


def test_amp_step_dtypes_and_finite_grads() -> None:
    dev = torch.device("cuda:0")
    model = build_model(SimpleNamespace(model="siamese_unet", encoder="resnet18", pretrained=False, shared_encoder=False, fusion="concat"), 0.1).to(dev)
    crit = DamageLoss([1.0, 1.0, 1.0]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    pre = torch.randn(2, 3, 256, 256, device=dev).contiguous(memory_format=torch.channels_last)
    post = torch.randn(2, 1, 256, 256, device=dev).contiguous(memory_format=torch.channels_last)
    mask = torch.randint(0, 4, (2, 256, 256), device=dev)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(pre, post)
    assert out["loc"].dtype == torch.float16 and out["dmg"].dtype == torch.float16
    loss, _ = crit({k: v.float() for k, v in out.items()}, mask)
    assert loss.dtype == torch.float32
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_gpu_resume_continuity(synth_tiles: Path, tmp_path: Path) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=6, log_every=1)
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(_gpu_args(cfg, a)) == 0
    assert main(_gpu_args(cfg, b, "--stop-after", "3")) == 0
    assert main(_gpu_args(cfg, b, "--resume", "auto")) == 0

    def losses(run: Path) -> dict[int, float]:
        recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        return {r["step"]: r["loss"] for r in recs if r["type"] == "train"}

    la, lb = losses(a), losses(b)
    assert abs(la[4] - lb[4]) < 1e-3, (la, lb)
    rep = json.loads((b / "final_report.json").read_text(encoding="utf-8"))
    # no skipped-ratio bound here: GradScaler skips its first steps while calibrating the scale (65536 -> ~16384)
    assert rep["status"] == "completed" and rep["step"] == 6


@pytest.mark.slow
def test_overfit_gate_real_tiles(tmp_path: Path) -> None:
    tiles = os.environ.get("DMGCD_TILES")
    if not tiles:
        pytest.skip("set DMGCD_TILES to the mounted bright-tiles-512-v1/tiles directory")
    cfg = tmp_path / "overfit.yaml"
    cfg.write_text(yaml.safe_dump({"base": str(REPO_ROOT / "configs" / "train_A.yaml"), "tiles_root": tiles}), encoding="utf-8")
    run = tmp_path / "overfit"
    assert main(_gpu_args(cfg, run, "--overfit")) == 0
    rep = json.loads((run / "final_report.json").read_text(encoding="utf-8"))
    assert rep["last_eval"]["F1_loc"] > 0.9 and rep["last_eval"]["F1_dmg"] > 0.7
