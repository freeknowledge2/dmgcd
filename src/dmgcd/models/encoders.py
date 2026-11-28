"""timm feature encoders for the change-detection models."""

from __future__ import annotations

from torch import nn

from dmgcd.errors import ConfigMismatchError

__all__ = ["EXPECTED_REDUCTIONS", "build_encoder"]

EXPECTED_REDUCTIONS = [2, 4, 8, 16, 32]


def build_encoder(name: str, in_chans: int, pretrained: bool) -> tuple[nn.Module, list[int], list[int]]:
    """Create a 5-level timm feature extractor.

    ``timm.create_model(name, features_only=True, out_indices=(0, 1, 2, 3, 4), in_chans=in_chans,
    pretrained=pretrained)``; with ``in_chans != 3`` timm adapts the pretrained stem (sums/repeats the
    RGB kernels).

    Returns:
        ``(module, channels, reductions)``; ``module(x)`` returns a list of 5 feature maps.

    Raises:
        ConfigMismatchError: reductions differ from ``[2, 4, 8, 16, 32]`` (message gives the actual list).
        ValueError: ``in_chans < 1``.
    """
    import timm

    if in_chans < 1:
        raise ValueError(f"in_chans must be >= 1, got {in_chans}")
    model = timm.create_model(name, features_only=True, out_indices=(0, 1, 2, 3, 4), in_chans=in_chans, pretrained=pretrained)
    channels = [int(c) for c in model.feature_info.channels()]
    reductions = [int(r) for r in model.feature_info.reduction()]
    if reductions != EXPECTED_REDUCTIONS:
        raise ConfigMismatchError(
            f"encoder {name}: feature reductions {reductions}, expected {EXPECTED_REDUCTIONS}",
            context={"encoder": name, "reductions": reductions, "expected": EXPECTED_REDUCTIONS},
        )
    return model, channels, reductions
