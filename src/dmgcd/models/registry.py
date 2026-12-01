"""Model registry: ``build_model(cfg, bldg_prior)`` picks the class by ``cfg.model``.

Registered: ``siamese_unet`` (Baseline A), ``crossattn_unet`` (Model B) and ``changemamba`` (Model B
only after a binding kernel gate; otherwise its constructor raises ``ModelUnavailableError``, exit 2).

``cfg.input_mode`` (research gate G1, default ``optical_sar``): with ``optical_only`` a forward pre-hook replaces the
``post`` input by zeros of the same shape, dtype and memory format before every forward pass. After the SAR
normalisation zero is the training-set mean SAR value, so the post branch sees one constant image and no SAR
information, while the architecture, the parameter count and the state_dict keys stay those of the base model
(the hook is not part of the state_dict). Every code path that builds a model through this function (training,
``evaluate_run``, ``eval`` / stress / calibration via ``inference.RunModel``, ``infer``) therefore sees the same input.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from dmgcd.errors import ConfigMismatchError
from dmgcd.models.changemamba_wrapper import ChangeMambaWrapper
from dmgcd.models.crossattn_unet import CrossAttnUNet
from dmgcd.models.siamese_unet import PseudoSiameseUNet

__all__ = ["MODEL_REGISTRY", "INPUT_MODES", "build_model", "blank_post_hook"]

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "siamese_unet": PseudoSiameseUNet,
    "crossattn_unet": CrossAttnUNet,
    "changemamba": ChangeMambaWrapper,
}
INPUT_MODES = ("optical_sar", "optical_only")


def blank_post_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Forward pre-hook of ``optical_only``: ``post`` (2nd positional or keyword argument) -> ``zeros_like(post)``."""
    if "post" in kwargs:
        kwargs = {**kwargs, "post": torch.zeros_like(kwargs["post"])}
    elif len(args) >= 2:
        args = (args[0], torch.zeros_like(args[1]), *args[2:])
    else:
        raise ValueError("optical_only model called without a post input")
    return args, kwargs


def build_model(cfg: Any, bldg_prior: float) -> nn.Module:
    """Instantiate ``MODEL_REGISTRY[cfg.model](cfg, bldg_prior=...)`` in ``channels_last`` memory format.

    Raises:
        ConfigMismatchError: unknown model name or input mode (exit 6), listing the registered names.
    """
    name = str(cfg.model)
    if name not in MODEL_REGISTRY:
        raise ConfigMismatchError(
            f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}", context={"model": name, "registered": sorted(MODEL_REGISTRY)}
        )
    mode = str(getattr(cfg, "input_mode", "optical_sar"))
    if mode not in INPUT_MODES:
        raise ConfigMismatchError(f"unknown input_mode {mode!r}; known: {list(INPUT_MODES)}", context={"input_mode": mode})
    model = MODEL_REGISTRY[name](cfg, bldg_prior=bldg_prior)
    model.input_mode = mode  # type: ignore[assignment]
    if mode == "optical_only":
        model.register_forward_pre_hook(blank_post_hook, with_kwargs=True)
    return model.to(memory_format=torch.channels_last)
