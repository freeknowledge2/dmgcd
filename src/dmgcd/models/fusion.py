"""Per-scale fusion of pre- and post-event features."""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["ConcatFusion", "DiffConcatFusion", "build_fusion"]


class ConcatFusion(nn.Module):
    """``cat(a, b)`` -> Conv1x1 (no bias) -> BatchNorm -> ReLU."""

    def __init__(self, c_a: int, c_b: int, c_out: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(c_a + c_b, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return self.proj(torch.cat([a, b], dim=1))


class DiffConcatFusion(nn.Module):
    """``cat(a, b, |a - b|)`` -> Conv1x1 (no bias) -> BatchNorm -> ReLU; requires ``c_a == c_b``."""

    def __init__(self, c_a: int, c_b: int, c_out: int) -> None:
        super().__init__()
        if c_a != c_b:
            raise ValueError(f"DiffConcatFusion needs equal channel counts, got {c_a} and {c_b}")
        self.proj = nn.Sequential(nn.Conv2d(3 * c_a, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return self.proj(torch.cat([a, b, (a - b).abs()], dim=1))


_FUSIONS = {"concat": ConcatFusion, "diffconcat": DiffConcatFusion}


def build_fusion(kind: str, c_a: int, c_b: int, c_out: int) -> nn.Module:
    """Fusion module by name (``concat`` | ``diffconcat``).

    Raises:
        ValueError: unknown name.
    """
    if kind not in _FUSIONS:
        raise ValueError(f"unknown fusion {kind!r}; known: {sorted(_FUSIONS)}")
    return _FUSIONS[kind](c_a, c_b, c_out)
