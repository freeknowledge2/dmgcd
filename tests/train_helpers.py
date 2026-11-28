"""Helpers for Stage 3 tests: tiny training configs on the synthetic 32 px tiles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_CFG: dict[str, Any] = {
    "model": "siamese_unet",
    "encoder": "resnet18",
    "pretrained": False,
    "shared_encoder": False,
    "fusion": "concat",
    "batch_size": 2,
    "max_iters": 20,
    "eval_every": 1000,
    "log_every": 5,
    "warmup_iters": 5,
    "track": "research",
    "sources": ["bright:@rcore"],
    "splits": {"train": ["train"], "val": ["val_iid"]},
}


def write_aug32(directory: Path) -> Path:
    """``configs/aug.yaml`` with 32 px tiles (the synthetic fixture's size)."""
    path = Path(directory) / "aug32.yaml"
    path.write_text(yaml.safe_dump({"base": str(REPO_ROOT / "configs" / "aug.yaml"), "loader": {"tile_size": 32}}), encoding="utf-8")
    return path


def write_train_config(directory: Path, tiles: Path, name: str = "train.yaml", **over: Any) -> Path:
    """A training config for ``tiles`` (synthetic 32 px), with ``over`` merged on top."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {**BASE_CFG, "tiles_root": str(tiles), "aug": str(write_aug32(directory)), **over}
    path = directory / name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def train_args(cfg: Path, run_dir: Path, *extra: str, seed: int = 0) -> list[str]:
    """Standard CPU-debug arguments."""
    return ["--config", str(cfg), "--run-dir", str(run_dir), "--seed", str(seed), "--device", "cpu", "--cpu-debug", "--num-workers", "0", *extra]


def report(run_dir: Path) -> dict[str, Any]:
    """``run_dir/report.json`` written by ``@cli_entry``."""
    return json.loads((Path(run_dir) / "report.json").read_text(encoding="utf-8"))
