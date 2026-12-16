"""Audit checks of the official BRIGHT code (Phase 01, P01-4) against ``configs/v2/upstream_bright.lock.json``.

The lock test always runs. The tracing tests need a local clone at the locked commit, given by the environment
variable ``DMGCD_BRIGHT_REF``; they import the upstream dataset class with a fake file list (no images are read).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "configs" / "v2" / "upstream_bright.lock.json").read_text(encoding="utf-8"))


def test_lock_names_the_frozen_commit() -> None:
    assert LOCK["commit"] == "59269142f3a3550320513e362692732f46486985"
    assert "bda_benchmark/script/standard_ML/train_UNet.py" in LOCK["files"]


def _clone() -> Path:
    ref = os.environ.get("DMGCD_BRIGHT_REF")
    if not ref or not (Path(ref) / "bda_benchmark").is_dir():
        pytest.skip("set DMGCD_BRIGHT_REF to a ChenHongruixuan/BRIGHT clone at the locked commit")
    return Path(ref)


def test_clone_matches_lock() -> None:
    root = _clone()
    for rel, sha in LOCK["files"].items():
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == sha, rel


def test_split_lists_match_repo_copy() -> None:
    root = _clone()
    for part in ("train", "val", "test"):
        up = [s.strip() for s in (root / f"bda_benchmark/dataset/splitname/standard_ML/{part}_set.txt").read_text().splitlines() if s.strip()]
        ours = [s.strip() for s in (ROOT / f"configs/splits/bright_official_standard_ML/{part}_set.txt").read_text().splitlines() if s.strip()]
        assert up == ours, part


def test_max_iters_is_a_sample_count() -> None:
    root = _clone()
    pytest.importorskip("imageio")
    pytest.importorskip("cv2")
    sys.path.insert(0, str(root / "bda_benchmark"))
    try:
        from dataset.make_data_loader import MultimodalDamageAssessmentDatset  # type: ignore[import-not-found]
        from torch.utils.data import DataLoader
    finally:
        sys.path.pop(0)
    names = [s.strip() for s in (root / "bda_benchmark/dataset/splitname/standard_ML/train_set.txt").read_text().splitlines() if s.strip()]
    ds = MultimodalDamageAssessmentDatset("/nonexistent", names, crop_size=640, max_iters=800000, type="train")
    assert len(names) == 2918 and len(ds) == 800000
    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=False)
    assert len(loader) == 50000 == math.ceil(800000 / 16)        # optimizer steps of the README recipe
    assert 800000 / len(names) == pytest.approx(274.16, abs=0.01)  # passes over the training tiles
