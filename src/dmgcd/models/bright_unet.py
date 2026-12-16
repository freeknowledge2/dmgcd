"""UNet of the official BRIGHT benchmark (reference model of experiment E1, ``RESEARCH_PROTOCOL.md`` 1.1).

Architecture copied from ``bda_benchmark/model/UNet.py`` of github.com/ChenHongruixuan/BRIGHT (Apache-2.0, registry
entry ``bright_benchmark_code``; read 2026-12-15), unchanged so that the published ``state_dict`` loads with
``strict=True``. It is a plain 5-level UNet (Ronneberger et al. 2015) with BatchNorm, input = 6 channels
``cat(pre RGB, SAR x3)`` with ImageNet normalisation on the 0..255 scale, output = 4-class logits
(0 background, 1 intact, 2 damaged, 3 destroyed); the official prediction is ``argmax`` over the 4 classes.

This module only *evaluates* published weights; nothing in dmgcd trains it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from dmgcd.errors import DataIntegrityError

__all__ = ["BRIGHT_MEAN", "BRIGHT_STD", "BrightUNet", "bright_input", "load_bright_unet"]

# imutils.normalize_img of the official repo (ImageNet statistics on the 0..255 scale), applied to pre and to the
# SAR band replicated to 3 channels.
BRIGHT_MEAN = (123.675, 116.28, 103.53)
BRIGHT_STD = (58.395, 57.12, 57.375)


class _ConvBlock(nn.Module):
    """Two 3x3 conv + BatchNorm + ReLU (attribute name ``block`` as in the official code)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block."""
        return self.block(x)


class BrightUNet(nn.Module):
    """Official BRIGHT UNet; parameter names match the published checkpoints.

    Args:
        in_channels: 6 for the standard ML setup (pre RGB + SAR x3).
        num_classes: 4.
    """

    def __init__(self, in_channels: int = 6, num_classes: int = 4) -> None:
        super().__init__()
        self.encoder1 = _ConvBlock(in_channels, 64)
        self.encoder2 = _ConvBlock(64, 128)
        self.encoder3 = _ConvBlock(128, 256)
        self.encoder4 = _ConvBlock(256, 512)
        self.encoder5 = _ConvBlock(512, 1024)
        self.decoder4 = _ConvBlock(512 * 2, 512)
        self.decoder3 = _ConvBlock(256 * 2, 256)
        self.decoder2 = _ConvBlock(128 * 2, 128)
        self.decoder1 = _ConvBlock(64 * 2, 64)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, 6, H, W)`` normalised input -> ``(B, 4, H, W)`` logits; H and W must be multiples of 16."""
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))
        enc5 = self.encoder5(self.pool(enc4))
        dec4 = self.decoder4(torch.cat((self.upconv4(enc5), enc4), dim=1))
        dec3 = self.decoder3(torch.cat((self.upconv3(dec4), enc3), dim=1))
        dec2 = self.decoder2(torch.cat((self.upconv2(dec3), enc2), dim=1))
        dec1 = self.decoder1(torch.cat((self.upconv1(dec2), enc1), dim=1))
        return self.final_conv(dec1)


def bright_input(pre: Tensor, post: Tensor) -> Tensor:
    """Loader tensors -> official BRIGHT input.

    Args:
        pre: uint8 ``(B, 3, H, W)`` RGB (dmgcd tile contract).
        post: uint8 ``(B, 1, H, W)`` SAR.

    Returns:
        float32 ``(B, 6, H, W)``: ``cat(norm(pre), norm(post x3))`` with :data:`BRIGHT_MEAN` / :data:`BRIGHT_STD`.

    Raises:
        DataIntegrityError: wrong dtype or channel count.
    """
    if pre.dtype != torch.uint8 or post.dtype != torch.uint8:
        raise DataIntegrityError(f"bright_input expects uint8 tiles, got pre {pre.dtype}, post {post.dtype}",
                                 context={"pre_dtype": str(pre.dtype), "post_dtype": str(post.dtype)})
    if pre.ndim != 4 or pre.shape[1] != 3 or post.ndim != 4 or post.shape[1] != 1 or pre.shape[2:] != post.shape[2:]:
        raise DataIntegrityError(f"bright_input expects pre (B,3,H,W) and post (B,1,H,W), got {tuple(pre.shape)} and {tuple(post.shape)}",
                                 context={"pre_shape": list(pre.shape), "post_shape": list(post.shape)})
    mean = torch.tensor(BRIGHT_MEAN, dtype=torch.float32, device=pre.device).view(1, 3, 1, 1)
    std = torch.tensor(BRIGHT_STD, dtype=torch.float32, device=pre.device).view(1, 3, 1, 1)
    pre_n = (pre.float() - mean) / std
    post_n = (post.float().expand(-1, 3, -1, -1) - mean) / std
    return torch.cat([pre_n, post_n], dim=1)


def _clean_state_dict(raw: Any, path: Path) -> dict[str, Tensor]:
    """Accept a bare ``state_dict`` or one nested under ``state_dict`` / ``model``; strip a DataParallel ``module.`` prefix."""
    sd = raw
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(sd, Mapping) and key in sd and isinstance(sd[key], Mapping):
            sd = sd[key]
    if not isinstance(sd, Mapping) or not sd or not all(isinstance(v, Tensor) for v in sd.values()):
        raise DataIntegrityError(f"{path}: not a tensor state_dict (top-level type {type(raw).__name__})", context={"path": str(path)})
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_bright_unet(path: Path, device: torch.device | str = "cpu") -> BrightUNet:
    """Load published BRIGHT UNet weights with ``strict=True`` and return the model in eval mode.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        DataIntegrityError: the file is not a UNet state_dict (missing / unexpected keys or shape mismatch).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"BRIGHT UNet weights not found: {path}")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = _clean_state_dict(raw, path)
    model = BrightUNet()
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as exc:
        raise DataIntegrityError(f"{path}: weights do not match the official BRIGHT UNet: {str(exc)[:500]}",
                                 context={"path": str(path), "n_keys": len(sd)}) from exc
    return model.to(device).eval()
