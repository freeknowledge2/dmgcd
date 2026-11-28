"""train.py wiring: no reimplementation (static), float32-only model inputs and the train/eval aug flags (dynamic)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch

from dmgcd.data.augmentations import GpuPairAugment
from dmgcd.models.registry import MODEL_REGISTRY
from dmgcd.models.siamese_unet import PseudoSiameseUNet
from dmgcd.train import main
from train_helpers import report, train_args, write_train_config

TRAIN_SRC = Path(__file__).resolve().parents[1] / "src" / "dmgcd" / "train.py"


def _calls(src: str) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                names.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                parts = [fn.attr]
                v = fn.value
                while isinstance(v, ast.Attribute):
                    parts.append(v.attr)
                    v = v.value
                if isinstance(v, ast.Name):
                    parts.append(v.id)
                names.add(".".join(reversed(parts)))
    return names


def test_static_no_reimplementation() -> None:
    src = TRAIN_SRC.read_text(encoding="utf-8")
    calls = _calls(src)
    assert "torch.save" not in calls and "torch.load" not in calls
    assert not any(c.endswith("DataLoader") for c in calls)
    for cls in MODEL_REGISTRY.values():
        assert cls.__name__ not in calls, f"train.py constructs {cls.__name__} directly"
    for needed in ("build_model", "DamageLoss", "build_train_loader", "build_eval_loader", "GpuPairAugment", "DamageMetrics",
                   "save_checkpoint", "load_checkpoint", "capture_rng_state", "restore_rng_state", "config_hash",
                   "validate_track", "load_precision_lock", "require_free_gb", "register_shutdown_handlers"):
        assert needed in calls, f"train.py does not call {needed}"


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    rec: dict[str, list[Any]] = {"model": [], "aug": []}
    orig_fwd, orig_aug = PseudoSiameseUNet.forward, GpuPairAugment.forward

    def fwd(self: PseudoSiameseUNet, pre: torch.Tensor, post: torch.Tensor) -> dict[str, torch.Tensor]:
        rec["model"].append((pre.dtype, post.dtype, torch.is_inference_mode_enabled()))
        return orig_fwd(self, pre, post)

    def aug(self: GpuPairAugment, batch: Any, train: bool) -> dict[str, Any]:
        rec["aug"].append((bool(train), torch.is_inference_mode_enabled()))
        return orig_aug(self, batch, train=train)

    monkeypatch.setattr(PseudoSiameseUNet, "forward", fwd)
    monkeypatch.setattr(GpuPairAugment, "forward", aug)
    return rec


def test_dynamic_dtypes_and_aug_flags(synth_tiles: Path, tmp_path: Path, spies: dict[str, list[Any]]) -> None:
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=3, eval_every=2)
    assert main(train_args(cfg, tmp_path / "run")) == 0
    assert spies["model"] and all(p == torch.float32 and q == torch.float32 for p, q, _ in spies["model"])
    train_calls = [t for t, inf in spies["aug"] if not inf]
    eval_calls = [t for t, inf in spies["aug"] if inf]
    assert len(train_calls) == 3 and all(train_calls)
    assert eval_calls and not any(eval_calls)
    assert any(inf for *_, inf in spies["model"]) and any(not inf for *_, inf in spies["model"])


def test_overfit_mode_uses_no_augmentation(synth_tiles: Path, tmp_path: Path, spies: dict[str, list[Any]]) -> None:
    cfg = write_train_config(tmp_path, synth_tiles)
    import dmgcd.data.dataset as ds_mod

    geom_cfgs: list[Any] = []
    orig_geom = ds_mod.geom_augment

    def geom_spy(pre: Any, post: Any, mask: Any, rng: Any, cfg: Any) -> Any:
        geom_cfgs.append(cfg)
        return orig_geom(pre, post, mask, rng, cfg)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ds_mod, "geom_augment", geom_spy)
    try:
        code = main(train_args(cfg, tmp_path / "run", "--overfit", "--max-iters", "2"))
    finally:
        monkeypatch.undo()
    assert code in (0, 8)  # 2 iterations cannot pass the overfit gate; only the wiring is checked here
    assert spies["aug"] and not any(t for t, _ in spies["aug"])
    assert all(p == torch.float32 for p, _, _ in spies["model"])
    assert geom_cfgs and all(c.p_hflip == 0.0 and c.p_vflip == 0.0 and not c.rot90 for c in geom_cfgs)


def test_normal_training_keeps_cpu_geometry(synth_tiles: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dmgcd.data.dataset as ds_mod

    geom_cfgs: list[Any] = []
    orig_geom = ds_mod.geom_augment
    monkeypatch.setattr(ds_mod, "geom_augment", lambda pre, post, mask, rng, cfg: (geom_cfgs.append(cfg), orig_geom(pre, post, mask, rng, cfg))[1])
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=2)
    assert main(train_args(cfg, tmp_path / "run")) == 0
    assert geom_cfgs and all(c.p_hflip == 0.5 and c.rot90 for c in geom_cfgs)


def test_bypassing_gpu_aug_is_a_type_error(synth_tiles: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GpuPairAugment, "forward", lambda self, batch, train: dict(batch))
    cfg = write_train_config(tmp_path, synth_tiles, max_iters=2)
    run = tmp_path / "run"
    assert main(train_args(cfg, run)) == 1
    rep = report(run)
    assert rep["error_type"] == "TypeError" and "GpuPairAugment" in rep["message"]
