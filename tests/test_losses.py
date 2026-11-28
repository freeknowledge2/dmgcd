"""DamageLoss: FP32 guard, no-building case, decrease on a fixed batch; class weights from the manifest."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from dmgcd.errors import DataIntegrityError
from dmgcd.losses import DamageLoss, compute_class_weights
from dmgcd.models.registry import build_model


def _out(b: int = 2, h: int = 16, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {"loc": torch.randn(b, 1, h, h, generator=g).to(dtype).requires_grad_(), "dmg": torch.randn(b, 3, h, h, generator=g).to(dtype).requires_grad_()}


def test_fp16_inputs_rejected() -> None:
    crit = DamageLoss([1.0, 1.0, 1.0])
    with pytest.raises(TypeError, match="FP32"):
        crit(_out(dtype=torch.float16), torch.zeros(2, 16, 16, dtype=torch.int64))


def test_finite_without_buildings_and_graph_kept() -> None:
    crit = DamageLoss([1.0, 2.0, 3.0])
    out = _out()
    loss, parts = crit(out, torch.zeros(2, 16, 16, dtype=torch.int64))
    assert torch.isfinite(loss) and parts["dmg_ce"] == 0.0 and parts["dmg_dice"] == 0.0
    loss.backward()
    assert out["dmg"].grad is not None and float(out["dmg"].grad.abs().sum()) == 0.0
    all_ignored = torch.full((2, 16, 16), 255, dtype=torch.int64)
    loss2, _ = crit(_out(), all_ignored)
    assert torch.isfinite(loss2) and float(loss2.detach()) == 0.0


def test_parts_sum_and_weights() -> None:
    mask = torch.randint(0, 4, (2, 16, 16))
    mask[0, :2] = 255
    loss, parts = DamageLoss([1.0, 1.0, 1.0], w_loc=0.5, w_dmg=2.0)(_out(), mask)
    expect = 0.5 * (parts["loc_bce"] + parts["loc_dice"]) + 2.0 * (parts["dmg_ce"] + parts["dmg_dice"])
    assert abs(float(loss) - expect) < 1e-5 and abs(parts["loss"] - expect) < 1e-5
    with pytest.raises(ValueError):
        DamageLoss([1.0, 0.0, 1.0])


def test_loss_decreases_in_30_steps() -> None:
    torch.manual_seed(0)
    model = build_model(SimpleNamespace(model="siamese_unet", encoder="resnet18", pretrained=False, shared_encoder=False, fusion="concat"), bldg_prior=0.2)
    pre, post = torch.randn(2, 3, 64, 64), torch.randn(2, 1, 64, 64)
    mask = torch.zeros(2, 64, 64, dtype=torch.int64)
    mask[:, 10:30, 10:30] = 1
    mask[:, 35:50, 35:50] = 2
    mask[0, 5:12, 40:60] = 3
    crit = DamageLoss([1.0, 1.5, 2.0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(30):
        loss, _ = crit({k: v.float() for k, v in model(pre, post).items()}, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.7 * losses[0], losses


def _manifest(path: Path, px: dict[str, list[int]], split: str = "train") -> Path:
    n = len(px["px_1"])
    df = pd.DataFrame({"split": [split] * n, "px_0": [100] * n, **px, "px_255": [0] * n})
    df.to_parquet(path, index=False)
    return path


def test_compute_class_weights(tmp_path: Path) -> None:
    m = _manifest(tmp_path / "m.parquet", {"px_1": [800, 100], "px_2": [100, 50], "px_3": [10, 0]})
    w = compute_class_weights(m, "train", tmp_path / "class_weights.json")
    f = np.array([900, 150, 10], dtype=np.float64) / 1060
    raw = f ** -0.5
    expect = np.clip(raw / raw.mean(), 0.5, 10.0)
    assert np.allclose(w, expect) and len(w) == 3
    saved = json.loads((tmp_path / "class_weights.json").read_text(encoding="utf-8"))
    assert np.allclose(saved["weights"], w)
    zero = _manifest(tmp_path / "z.parquet", {"px_1": [500], "px_2": [100], "px_3": [0]})
    assert compute_class_weights(zero)[2] == 10.0
    with pytest.raises(DataIntegrityError, match="split"):
        compute_class_weights(m, "val_iid")
    none = _manifest(tmp_path / "n.parquet", {"px_1": [0], "px_2": [0], "px_3": [0]})
    with pytest.raises(DataIntegrityError, match="no building"):
        compute_class_weights(none)
