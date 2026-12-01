"""input_mode (research protocol, gate G1): optical_only feeds a constant post image in every forward pass while
architecture, parameters and state_dict keys stay those of Baseline A."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from dmgcd.errors import ConfigMismatchError
from dmgcd.models.registry import INPUT_MODES, blank_post_hook, build_model
from dmgcd.train import load_train_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfgs() -> tuple[object, object]:
    a, _ = load_train_config(CONFIGS / "train_A.yaml")
    o, _ = load_train_config(CONFIGS / "train_A_optical_only.yaml")
    return dataclasses.replace(a, pretrained=False), dataclasses.replace(o, pretrained=False)


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, 64, 64, generator=g), torch.randn(2, 1, 64, 64, generator=g)


def test_configs_differ_only_by_input_mode() -> None:
    a, o = _cfgs()
    assert a.input_mode == "optical_sar" and o.input_mode == "optical_only"
    da, do = dataclasses.asdict(a), dataclasses.asdict(o)
    assert {k for k in da if da[k] != do[k]} == {"input_mode"}
    assert INPUT_MODES == ("optical_sar", "optical_only")


def test_optical_only_ignores_post_and_equals_zero_post_of_base_model() -> None:
    a, o = _cfgs()
    torch.manual_seed(0)
    base = build_model(a, bldg_prior=0.2).eval()
    torch.manual_seed(0)
    opt = build_model(o, bldg_prior=0.2).eval()
    assert list(base.state_dict()) == list(opt.state_dict())
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in opt.parameters())
    opt.load_state_dict(base.state_dict())
    pre, post = _inputs(0)
    _, post2 = _inputs(1)
    with torch.inference_mode():
        y1, y2 = opt(pre, post), opt(pre, post=post2 * 100.0)
        ref = base(pre, torch.zeros_like(post))
        sar = base(pre, post)
    for k in y1:
        assert torch.equal(y1[k], y2[k]), k
        assert torch.allclose(y1[k], ref[k], atol=1e-6), k
    assert any(not torch.allclose(y1[k], sar[k]) for k in y1)  # the base model does use SAR
    assert opt.input_mode == "optical_only" and base.input_mode == "optical_sar"


def test_no_gradient_reaches_post_input() -> None:
    _, o = _cfgs()
    model = build_model(o, bldg_prior=0.2).train()
    pre, post = _inputs(2)
    post.requires_grad_(True)
    out = model(pre, post)
    sum(v.float().mean() for v in out.values()).backward()
    assert post.grad is None or float(post.grad.abs().sum()) == 0.0


def test_hook_and_invalid_mode() -> None:
    pre, post = _inputs(3)
    args, kwargs = blank_post_hook(torch.nn.Identity(), (pre, post), {})
    assert torch.equal(args[0], pre) and float(args[1].abs().sum()) == 0.0 and kwargs == {}
    args, kwargs = blank_post_hook(torch.nn.Identity(), (pre,), {"post": post})
    assert float(kwargs["post"].abs().sum()) == 0.0
    with pytest.raises(ValueError):
        blank_post_hook(torch.nn.Identity(), (pre,), {})
    a, _ = _cfgs()
    with pytest.raises(ConfigMismatchError):
        dataclasses.replace(a, input_mode="sar_only")
    bad = dataclasses.replace(a)
    object.__setattr__(bad, "input_mode", "sar_only")
    with pytest.raises(ConfigMismatchError):
        build_model(bad, bldg_prior=0.2)
