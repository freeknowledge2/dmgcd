"""Model registry: ``build_model(cfg, bldg_prior)`` picks the class by ``cfg.model``.

Registered: ``siamese_unet`` (Baseline A), ``crossattn_unet`` (Model B) and ``changemamba`` (Model B
only after a binding kernel gate; otherwise its constructor raises ``ModelUnavailableError``, exit 2).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from dmgcd.errors import ConfigMismatchError
from dmgcd.models.changemamba_wrapper import ChangeMambaWrapper
from dmgcd.models.crossattn_unet import CrossAttnUNet
from dmgcd.models.siamese_unet import PseudoSiameseUNet

__all__ = ["MODEL_REGISTRY", "build_model"]

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "siamese_unet": PseudoSiameseUNet,
    "crossattn_unet": CrossAttnUNet,
    "changemamba": ChangeMambaWrapper,
}


def build_model(cfg: Any, bldg_prior: float) -> nn.Module:
    """Instantiate ``MODEL_REGISTRY[cfg.model](cfg, bldg_prior=...)`` in ``channels_last`` memory format.

    Raises:
        ConfigMismatchError: unknown model name (exit 6), listing the registered names.
    """
    name = str(cfg.model)
    if name not in MODEL_REGISTRY:
        raise ConfigMismatchError(
            f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}", context={"model": name, "registered": sorted(MODEL_REGISTRY)}
        )
    model = MODEL_REGISTRY[name](cfg, bldg_prior=bldg_prior)
    return model.to(memory_format=torch.channels_last)
