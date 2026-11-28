"""Baseline A: Pseudo-Siamese U-Net (two timm encoders, per-scale fusion, GroupNorm decoder)."""

from __future__ import annotations

import math
from typing import Any

from torch import Tensor, nn

from dmgcd.errors import ConfigMismatchError
from dmgcd.models.decoder import UNetDecoder
from dmgcd.models.encoders import build_encoder
from dmgcd.models.fusion import build_fusion

__all__ = ["PseudoSiameseUNet", "check_inputs", "prior_logit"]


def prior_logit(p: float) -> float:
    """``log(p / (1 - p))`` for ``p`` in (0.001, 0.999).

    Raises:
        ValueError: ``p`` outside the open interval.
    """
    if not 0.001 < float(p) < 0.999:
        raise ValueError(f"bldg_prior must be in (0.001, 0.999), got {p}")
    return math.log(p / (1.0 - p))


def check_inputs(pre: Tensor, post: Tensor, c_pre: int, c_post: int) -> None:
    """Validate ``pre (B,c_pre,H,W)`` / ``post (B,c_post,H,W)`` with H, W divisible by 32.

    Raises:
        ValueError: wrong rank, channels, batch/spatial mismatch or H, W not divisible by 32.
    """
    if pre.ndim != 4 or post.ndim != 4:
        raise ValueError(f"expected 4-D inputs, got pre {tuple(pre.shape)} post {tuple(post.shape)}")
    if pre.shape[1] != c_pre or post.shape[1] != c_post:
        raise ValueError(f"expected pre (B,{c_pre},H,W) and post (B,{c_post},H,W), got {tuple(pre.shape)} / {tuple(post.shape)}")
    if pre.shape[0] != post.shape[0] or pre.shape[2:] != post.shape[2:]:
        raise ValueError(f"pre {tuple(pre.shape)} and post {tuple(post.shape)} differ in batch or size")
    h, w = int(pre.shape[2]), int(pre.shape[3])
    if h % 32 or w % 32:
        raise ValueError(f"H and W must be divisible by 32, got {h}x{w}")


class PseudoSiameseUNet(nn.Module):
    """Two encoders (``enc_pre`` RGB, ``enc_post`` SAR) or one shared, fusion per scale, U-Net decoder.

    Args:
        cfg: object with ``encoder``, ``pretrained``, ``shared_encoder``, ``fusion`` and optionally
            ``in_chans_pre`` (3), ``in_chans_post`` (1), ``dec_channels`` ((256,128,64,32,16)).
        bldg_prior: building pixel share of the train split (from ``derived.json``, passed by train.py);
            initialises the localisation bias to ``log(p / (1 - p))``.

    Raises:
        ConfigMismatchError: ``shared_encoder`` with different input channel counts.
        ValueError: ``bldg_prior`` outside (0.001, 0.999).
    """

    def __init__(self, cfg: Any, bldg_prior: float) -> None:
        super().__init__()
        bias = prior_logit(bldg_prior)
        self.c_pre = int(getattr(cfg, "in_chans_pre", 3))
        self.c_post = int(getattr(cfg, "in_chans_post", 1))
        self.shared = bool(cfg.shared_encoder)
        if self.shared and self.c_pre != self.c_post:
            raise ConfigMismatchError(
                f"shared_encoder: true needs equal input channels, got pre {self.c_pre} and post {self.c_post}",
                context={"in_chans_pre": self.c_pre, "in_chans_post": self.c_post},
            )
        self.enc_pre, ch, _ = build_encoder(cfg.encoder, self.c_pre, bool(cfg.pretrained))
        if self.shared:
            self.enc_post = None
            ch_post = ch
        else:
            self.enc_post, ch_post, _ = build_encoder(cfg.encoder, self.c_post, bool(cfg.pretrained))
        self.fusions = nn.ModuleList(build_fusion(str(cfg.fusion), a, b, a) for a, b in zip(ch, ch_post))
        dec = tuple(getattr(cfg, "dec_channels", (256, 128, 64, 32, 16)))
        self.decoder = UNetDecoder(ch, dec)
        self.loc_head = nn.Conv2d(self.decoder.out_channels, 1, 1)
        self.dmg_head = nn.Conv2d(self.decoder.out_channels, 3, 1)
        nn.init.constant_(self.loc_head.bias, bias)
        self.bldg_prior = float(bldg_prior)

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        """Return logits ``{"loc": (B,1,H,W), "dmg": (B,3,H,W)}``."""
        check_inputs(pre, post, self.c_pre, self.c_post)
        f_pre = self.enc_pre(pre)
        f_post = (self.enc_pre if self.enc_post is None else self.enc_post)(post)
        fused = [fuse(a, b) for fuse, a, b in zip(self.fusions, f_pre, f_post)]
        x = self.decoder(fused)
        return {"loc": self.loc_head(x), "dmg": self.dmg_head(x)}
