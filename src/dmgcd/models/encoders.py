"""timm feature encoders for the change-detection models."""

from __future__ import annotations

from typing import Sequence

from torch import nn

from dmgcd.errors import ConfigMismatchError

__all__ = ["EXPECTED_REDUCTIONS", "EXPECTED_REDUCTIONS_4", "build_encoder"]

EXPECTED_REDUCTIONS = [2, 4, 8, 16, 32]
EXPECTED_REDUCTIONS_4 = [4, 8, 16, 32]  # ConvNeXt-style encoders (stride-4 patchify stem)


def build_encoder(
    name: str,
    in_chans: int,
    pretrained: bool,
    *,
    out_indices: Sequence[int] = (0, 1, 2, 3, 4),
    expected: Sequence[int] = tuple(EXPECTED_REDUCTIONS),
) -> tuple[nn.Module, list[int], list[int]]:
    """Create a timm feature extractor.

    ``timm.create_model(name, features_only=True, out_indices=out_indices, in_chans=in_chans,
    pretrained=pretrained)``; with ``in_chans != 3`` timm adapts the pretrained stem (sums/repeats the
    RGB kernels). The defaults give the 5-level (1/2 .. 1/32) encoders of Baseline A; Model B passes
    ``out_indices=(0, 1, 2, 3)`` and ``expected=EXPECTED_REDUCTIONS_4`` for ConvNeXt.

    Returns:
        ``(module, channels, reductions)``; ``module(x)`` returns one feature map per out index.

    Raises:
        ConfigMismatchError: reductions differ from ``expected`` (message gives the actual list).
        ValueError: ``in_chans < 1``.
    """
    import timm

    if in_chans < 1:
        raise ValueError(f"in_chans must be >= 1, got {in_chans}")
    model = timm.create_model(name, features_only=True, out_indices=tuple(out_indices), in_chans=in_chans, pretrained=pretrained)
    channels = [int(c) for c in model.feature_info.channels()]
    reductions = [int(r) for r in model.feature_info.reduction()]
    want = [int(r) for r in expected]
    if reductions != want:
        raise ConfigMismatchError(
            f"encoder {name}: feature reductions {reductions}, expected {want}",
            context={"encoder": name, "reductions": reductions, "expected": want},
        )
    return model, channels, reductions
