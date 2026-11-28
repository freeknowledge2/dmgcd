"""U-Net decoder with GroupNorm (batch-size independent, safe for batch 8 per GPU)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["gn_groups", "ConvGNReLU", "UNetDecoder"]


def gn_groups(c: int, max_groups: int = 32) -> int:
    """Largest divisor of ``c`` that is <= ``max_groups``."""
    for g in range(min(c, max_groups), 0, -1):
        if c % g == 0:
            return g
    return 1


class ConvGNReLU(nn.Sequential):
    """Conv3x3 (no bias) -> GroupNorm(gn_groups(c_out)) -> ReLU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(gn_groups(c_out), c_out), nn.ReLU(inplace=True))


class _Block(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(ConvGNReLU(c_in + c_skip, c_out), ConvGNReLU(c_out, c_out))

    def forward(self, x: Tensor, skip: Tensor | None) -> Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.convs(x)


class UNetDecoder(nn.Module):
    """From the 1/32 feature: 4 blocks (upsample x2 bilinear -> cat skip -> 2x[Conv3x3-GN-ReLU]) up to
    1/2, then one block to full resolution without a skip.

    Args:
        enc_channels: channels of the 5 encoder levels (reductions 2, 4, 8, 16, 32).
        dec_channels: output channels of the 5 decoder blocks.
    """

    def __init__(self, enc_channels: Sequence[int], dec_channels: Sequence[int] = (256, 128, 64, 32, 16)) -> None:
        super().__init__()
        if len(enc_channels) != 5 or len(dec_channels) != 5:
            raise ValueError(f"need 5 encoder and 5 decoder levels, got {list(enc_channels)} / {list(dec_channels)}")
        skips = [enc_channels[3], enc_channels[2], enc_channels[1], enc_channels[0], 0]
        blocks, c_in = [], enc_channels[4]
        for c_skip, c_out in zip(skips, dec_channels):
            blocks.append(_Block(c_in, c_skip, c_out))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = int(dec_channels[-1])

    def forward(self, feats: Sequence[Tensor]) -> Tensor:
        x = feats[4]
        skips = [feats[3], feats[2], feats[1], feats[0], None]
        for block, skip in zip(self.blocks, skips):
            x = block(x, skip)
        return x
