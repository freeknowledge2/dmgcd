"""Model B (fallback of ChangeMamba): CrossAttn-UNet.

Two ConvNeXt encoders (``enc_pre`` RGB, ``enc_post`` SAR; reductions 4, 8, 16, 32) plus a stride-2
stem skip on each input (Conv3x3 s2 -> GN -> GELU, 32 channels) give five scales 1/2 .. 1/32.
Fusion: 1/2, 1/4, 1/8 -> :class:`~dmgcd.models.fusion.ConcatFusion`; 1/16 and 1/32 ->
:class:`BiCrossAttentionFusion` (optical queries attend to SAR keys/values and vice versa). The
GroupNorm U-Net decoder and the two 1x1 heads are the Stage 3 ones, and the localisation bias starts at
``log(p / (1 - p))`` of the train building share exactly as in :class:`PseudoSiameseUNet`.

Precision: everything runs under the caller's FP16 autocast; attention uses
``F.scaled_dot_product_attention`` without forcing a backend (on T4 PyTorch picks the memory-efficient
kernel for FP16). The output tensors keep the ``channels_last`` layout of the inputs.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dmgcd.errors import ConfigMismatchError
from dmgcd.models.decoder import UNetDecoder, gn_groups
from dmgcd.models.encoders import EXPECTED_REDUCTIONS_4, build_encoder
from dmgcd.models.fusion import ConcatFusion
from dmgcd.models.siamese_unet import check_inputs, prior_logit

__all__ = ["STEM_CHANNELS", "StemSkip", "sincos_pe_2d", "BiCrossAttentionFusion", "CrossAttnUNet"]

STEM_CHANNELS = 32


class StemSkip(nn.Sequential):
    """Full-resolution input -> 1/2 feature: Conv3x3 stride 2 (no bias) -> GroupNorm -> GELU."""

    def __init__(self, c_in: int, c_out: int = STEM_CHANNELS) -> None:
        super().__init__(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False), nn.GroupNorm(gn_groups(c_out), c_out), nn.GELU())


def sincos_pe_2d(h: int, w: int, c: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
    """2-D sine/cosine positional encoding ``(h*w, c)`` (row-major tokens, as ``x.flatten(2)``).

    The first ``c/2`` channels encode the row, the last ``c/2`` the column; each half is
    ``[sin(pos * f_k), cos(pos * f_k)]`` with ``f_k = 10000^(-k / (c/4))``.

    Raises:
        ConfigMismatchError: ``c`` not divisible by 4.
    """
    if c % 4:
        raise ConfigMismatchError(f"2-D sinusoidal PE needs channels divisible by 4, got {c}", context={"channels": c})
    quarter = c // 4
    freq = torch.exp(-math.log(10000.0) * torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    ys = torch.arange(h, dtype=torch.float32, device=device)[:, None] * freq[None]  # (h, c/4)
    xs = torch.arange(w, dtype=torch.float32, device=device)[:, None] * freq[None]  # (w, c/4)
    pe_y = torch.cat([ys.sin(), ys.cos()], dim=1)[:, None, :].expand(h, w, 2 * quarter)
    pe_x = torch.cat([xs.sin(), xs.cos()], dim=1)[None, :, :].expand(h, w, 2 * quarter)
    return torch.cat([pe_y, pe_x], dim=2).reshape(h * w, c).to(dtype)


class _CrossBlock(nn.Module):
    """One direction: ``q + Attn(LN(q), LN(kv))`` followed by ``x + MLP(LN(x))`` (MLP ratio 2)."""

    def __init__(self, c: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm_q = nn.LayerNorm(c)
        self.norm_kv = nn.LayerNorm(c)
        self.q = nn.Linear(c, c)
        self.kv = nn.Linear(c, 2 * c)
        self.out = nn.Linear(c, c)
        hidden = int(round(c * mlp_ratio))
        self.norm_mlp = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, c))

    def forward(self, q_tokens: Tensor, kv_tokens: Tensor) -> Tensor:
        b, n, c = q_tokens.shape
        d = c // self.heads
        q = self.q(self.norm_q(q_tokens)).view(b, n, self.heads, d).transpose(1, 2)
        k, v = self.kv(self.norm_kv(kv_tokens)).view(b, kv_tokens.shape[1], 2, self.heads, d).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v)  # backend chosen by PyTorch
        x = q_tokens + self.out(att.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.norm_mlp(x))


class BiCrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention fusion of an optical and a SAR feature map with ``c`` channels.

    Tokens ``(B, HW, C)`` + 2-D sinusoidal PE; ``Q_opt x K/V_sar`` and ``Q_sar x K/V_opt`` (pre-LN,
    residual, MLP ratio 2); the two results are concatenated -> Conv1x1 (no bias) -> GroupNorm.

    Args:
        c: channels of both inputs (``c % heads == 0`` and ``c % 4 == 0``).
        heads: attention heads.
        mlp_ratio: hidden width of the MLP relative to ``c``.

    Raises:
        ConfigMismatchError: ``c`` not divisible by ``heads`` or by 4.
    """

    def __init__(self, c: int, heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        if heads < 1 or c % heads:
            raise ConfigMismatchError(f"BiCrossAttentionFusion: channels {c} not divisible by heads {heads}", context={"channels": c, "heads": heads})
        if c % 4:
            raise ConfigMismatchError(f"BiCrossAttentionFusion: channels {c} not divisible by 4 (2-D PE)", context={"channels": c})
        self.c, self.heads = int(c), int(heads)
        self.opt_from_sar = _CrossBlock(c, heads, mlp_ratio)
        self.sar_from_opt = _CrossBlock(c, heads, mlp_ratio)
        self.proj = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.GroupNorm(gn_groups(c), c))

    def forward(self, opt: Tensor, sar: Tensor) -> Tensor:
        """``opt``, ``sar``: ``(B, C, H, W)`` -> fused ``(B, C, H, W)``."""
        if opt.shape != sar.shape or opt.shape[1] != self.c:
            raise ValueError(f"BiCrossAttentionFusion({self.c}): got opt {tuple(opt.shape)} and sar {tuple(sar.shape)}")
        b, c, h, w = opt.shape
        pe = sincos_pe_2d(h, w, c, device=opt.device, dtype=opt.dtype)[None]
        t_opt = opt.flatten(2).transpose(1, 2) + pe
        t_sar = sar.flatten(2).transpose(1, 2) + pe
        o_opt = self.opt_from_sar(t_opt, t_sar)
        o_sar = self.sar_from_opt(t_sar, t_opt)

        def to_map(t: Tensor) -> Tensor:
            # (B, HW, C) row-major is exactly the channels_last memory layout of (B, C, H, W)
            return t.transpose(1, 2).reshape(b, c, h, w)

        fused = torch.cat([to_map(o_opt), to_map(o_sar)], dim=1)
        return self.proj(fused)


class CrossAttnUNet(nn.Module):
    """Model B: ConvNeXt encoders + stem skips, concat fusion at 1/2..1/8, cross attention at 1/16 and 1/32.

    Args:
        cfg: object with ``encoder`` (timm ConvNeXt name, e.g. ``convnext_tiny``), ``pretrained`` and
            optionally ``in_chans_pre`` (3), ``in_chans_post`` (1), ``dec_channels`` ((256,128,64,32,16)),
            ``attn_heads`` (8).
        bldg_prior: building pixel share of the train split (``derived.json``), initialises the
            localisation bias to ``log(p / (1 - p))``.

    Raises:
        ConfigMismatchError: the encoder does not have reductions 4, 8, 16, 32, or the 1/16 / 1/32 channels
            are not divisible by the attention heads.
        ValueError: ``bldg_prior`` outside (0.001, 0.999).
    """

    def __init__(self, cfg: Any, bldg_prior: float) -> None:
        super().__init__()
        bias = prior_logit(bldg_prior)
        self.c_pre = int(getattr(cfg, "in_chans_pre", 3))
        self.c_post = int(getattr(cfg, "in_chans_post", 1))
        heads = int(getattr(cfg, "attn_heads", 8))
        pretrained = bool(cfg.pretrained)
        self.enc_pre, ch, _ = build_encoder(cfg.encoder, self.c_pre, pretrained, out_indices=(0, 1, 2, 3), expected=EXPECTED_REDUCTIONS_4)
        self.enc_post, ch_post, _ = build_encoder(cfg.encoder, self.c_post, pretrained, out_indices=(0, 1, 2, 3), expected=EXPECTED_REDUCTIONS_4)
        if ch != ch_post:
            raise ConfigMismatchError(f"pre/post encoders differ in channels: {ch} vs {ch_post}", context={"pre": ch, "post": ch_post})
        self.stem_pre = StemSkip(self.c_pre)
        self.stem_post = StemSkip(self.c_post)
        enc_channels = [STEM_CHANNELS, *ch]
        self.fusions = nn.ModuleList([
            ConcatFusion(STEM_CHANNELS, STEM_CHANNELS, STEM_CHANNELS),
            ConcatFusion(ch[0], ch[0], ch[0]),
            ConcatFusion(ch[1], ch[1], ch[1]),
            BiCrossAttentionFusion(ch[2], heads=heads),
            BiCrossAttentionFusion(ch[3], heads=heads),
        ])
        dec = tuple(getattr(cfg, "dec_channels", (256, 128, 64, 32, 16)))
        self.decoder = UNetDecoder(enc_channels, dec)
        self.loc_head = nn.Conv2d(self.decoder.out_channels, 1, 1)
        self.dmg_head = nn.Conv2d(self.decoder.out_channels, 3, 1)
        nn.init.constant_(self.loc_head.bias, bias)
        self.bldg_prior = float(bldg_prior)
        self.enc_channels = enc_channels

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        """Return logits ``{"loc": (B,1,H,W), "dmg": (B,3,H,W)}``."""
        check_inputs(pre, post, self.c_pre, self.c_post)
        f_pre = [self.stem_pre(pre), *self.enc_pre(pre)]
        f_post = [self.stem_post(post), *self.enc_post(post)]
        fused = [fuse(a, b) for fuse, a, b in zip(self.fusions, f_pre, f_post)]
        x = self.decoder(fused)
        return {"loc": self.loc_head(x), "dmg": self.dmg_head(x)}
