"""Model zoo of DMGCD 2.0 campaign I: one interface for B-REDUCED, M1 and M2.

Every model takes the batch-contract tensors ``pre`` uint8 ``(B,3,H,W)`` and ``post`` uint8 ``(B,1,H,W)``, normalises
them itself (ImageNet statistics on the 0..255 scale, SAR replicated to 3 channels, exactly as
``bda_benchmark/dataset/imutils.normalize_img`` of BRIGHT @59269142) and returns ``{"dmg": (B,4,H,W)}`` logits
(0 background, 1 intact, 2 damaged, 3 destroyed; the prediction is ``argmax``), plus ``"loc": (B,2,H,W)`` for models
whose official recipe trains an auxiliary building head (DamageFormer).

* ``bright_unet`` (B-REDUCED): the official BRIGHT UNet on ``cat(pre, SAR x3)``, from scratch.
* ``dual_r34_unet`` (M1): two ResNet-34 encoders (optical and SAR, no weight sharing because the modalities differ),
  both initialised from timm ``resnet34.a1_in1k`` (Apache-2.0); the SAR band is replicated to 3 channels so the
  ImageNet stem is used unchanged; per-level fusion ``conv1x1(cat(f_pre, f_post, |f_pre - f_post|))`` and a UNet
  decoder to full resolution.
* ``damageformer`` (M2): port of ``bda_benchmark/model/DamageFormer.py`` (Apache-2.0, BRIGHT @59269142), two
  torchvision Swin-T encoders initialised from ``Swin_T_Weights.IMAGENET1K_V1``. Changes from upstream (all
  behaviour-preserving except the first, which fixes a crash): (1) ``swin_t(weights=Swin_T_Weights)`` passed the
  enum class and raises ``TypeError`` in torchvision >= 0.16-era ``WeightsEnum.verify`` (CPU-verified with 0.29.2);
  weights are now loaded from a local, sha256-checked file of ``IMAGENET1K_V1``; (2) optional gradient
  checkpointing per Swin stage (``grad_checkpoint``), off by default; (3) the input normalisation moved into the
  model; (4) outputs returned as a dict; (5) swin_t's unused final norm and ImageNet head are frozen
  (``requires_grad=False``; they receive no gradient upstream either, but DDP would otherwise stall on them). Architecture, channel widths, fusion and heads are unchanged.

Pretrained weights are never downloaded here: ``encoder_weights`` points to a file produced by
``tools/research_v2/fetch_weights.py`` (Kaggle CPU session) and its sha256 must match ``encoder_weights_sha256``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from dmgcd.errors import ConfigMismatchError, DataIntegrityError
from dmgcd.io_utils import sha256_file
from dmgcd.models.bright_unet import BRIGHT_MEAN, BRIGHT_STD, BrightUNet
from dmgcd.v2.lovasz import lovasz_softmax

__all__ = ["MODELS", "normalise_pair", "BrightUNetV2", "DualResNet34UNet", "DamageFormerV2", "build_model", "loss_for",
           "count_parameters", "load_encoder_weights"]


def normalise_pair(pre: Tensor, post: Tensor) -> tuple[Tensor, Tensor]:
    """uint8 ``pre (B,3,H,W)``, ``post (B,1,H,W)`` -> float32 ImageNet-normalised ``(B,3,H,W)`` each (SAR x3).

    Raises:
        DataIntegrityError: wrong dtype or shapes.
    """
    if pre.dtype != torch.uint8 or post.dtype != torch.uint8:
        raise DataIntegrityError(f"models expect uint8 inputs, got pre {pre.dtype}, post {post.dtype}", context={})
    if pre.ndim != 4 or pre.shape[1] != 3 or post.ndim != 4 or post.shape[1] != 1 or pre.shape[2:] != post.shape[2:]:
        raise DataIntegrityError(f"expected pre (B,3,H,W) and post (B,1,H,W), got {tuple(pre.shape)} and {tuple(post.shape)}",
                                 context={})
    mean = torch.tensor(BRIGHT_MEAN, dtype=torch.float32, device=pre.device).view(1, 3, 1, 1)
    std = torch.tensor(BRIGHT_STD, dtype=torch.float32, device=pre.device).view(1, 3, 1, 1)
    return (pre.float() - mean) / std, (post.float().expand(-1, 3, -1, -1) - mean) / std


def load_encoder_weights(module: nn.Module, path: str | Path, expected_sha256: str | None, *, drop_prefixes: tuple[str, ...] = ()) -> dict[str, Any]:
    """Load a sha256-checked state_dict into ``module`` (keys starting with ``drop_prefixes`` are ignored).

    Returns:
        ``{"path", "sha256", "missing", "unexpected"}``; ``missing`` must be empty (every encoder weight initialised).

    Raises:
        DataIntegrityError: file missing, sha256 mismatch, or encoder keys missing / shape mismatch.
    """
    p = Path(path)
    if not p.is_file():
        raise DataIntegrityError(f"encoder weights not found: {p} (run tools/research_v2/fetch_weights.py)", context={"path": str(p)})
    digest = sha256_file(p)
    if expected_sha256 and digest != expected_sha256:
        raise DataIntegrityError(f"encoder weights {p}: sha256 {digest[:12]}... != expected {expected_sha256[:12]}...",
                                 context={"path": str(p), "sha256": digest})
    sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith(drop_prefixes)}
    try:
        res = module.load_state_dict(sd, strict=False)
    except RuntimeError as exc:
        raise DataIntegrityError(f"encoder weights {p} do not fit the encoder: {str(exc)[:400]}", context={"path": str(p)}) from exc
    if res.missing_keys:
        raise DataIntegrityError(f"encoder weights {p} leave {len(res.missing_keys)} encoder tensors uninitialised, e.g. {res.missing_keys[:3]}",
                                 context={"path": str(p), "missing": res.missing_keys[:20]})
    return {"path": str(p), "sha256": digest, "missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}


class BrightUNetV2(nn.Module):
    """B-REDUCED: official BRIGHT UNet behind the common interface (from scratch, no pretrained weights)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = BrightUNet(in_channels=6, num_classes=4)

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        a, b = normalise_pair(pre, post)
        return {"dmg": self.net(torch.cat([a, b], dim=1).contiguous(memory_format=torch.channels_last))}


class _DecoderBlock(nn.Module):
    """Upsample x2, concatenate the skip, two 3x3 conv + BN + ReLU."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x: Tensor, skip: Tensor | None) -> Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class DualResNet34UNet(nn.Module):
    """M1: optical and SAR ResNet-34 encoders (separate weights), per-level fusion, UNet decoder, 4-class head.

    Args:
        encoder_weights: path of a timm ``resnet34.a1_in1k`` state_dict (``None`` = random init, tests only).
        encoder_weights_sha256: expected sha256 of that file.
    """

    def __init__(self, encoder_weights: str | None = None, encoder_weights_sha256: str | None = None) -> None:
        super().__init__()
        import timm

        self.enc_pre = timm.create_model("resnet34", pretrained=False, features_only=True)
        self.enc_post = timm.create_model("resnet34", pretrained=False, features_only=True)
        self.weights_info: list[dict[str, Any]] = []
        if encoder_weights:
            for enc in (self.enc_pre, self.enc_post):
                self.weights_info.append(load_encoder_weights(enc, encoder_weights, encoder_weights_sha256, drop_prefixes=("fc.",)))
        ch = self.enc_pre.feature_info.channels()                       # [64, 64, 128, 256, 512] at strides 2..32
        self.fuse = nn.ModuleList(nn.Sequential(nn.Conv2d(3 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)) for c in ch)
        dec = (256, 128, 64, 64)
        self.up4 = _DecoderBlock(ch[4], ch[3], dec[0])                   # 1/32 -> 1/16
        self.up3 = _DecoderBlock(dec[0], ch[2], dec[1])                  # -> 1/8
        self.up2 = _DecoderBlock(dec[1], ch[1], dec[2])                  # -> 1/4
        self.up1 = _DecoderBlock(dec[2], ch[0], dec[3])                  # -> 1/2
        self.up0 = _DecoderBlock(dec[3], 0, 32)                          # -> 1/1
        self.head = nn.Conv2d(32, 4, 1)

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        a, b = normalise_pair(pre, post)
        fa, fb = self.enc_pre(a), self.enc_post(b)
        f = [m(torch.cat([x, y, (x - y).abs()], dim=1)) for m, x, y in zip(self.fuse, fa, fb)]
        x = self.up4(f[4], f[3])
        x = self.up3(x, f[2])
        x = self.up2(x, f[1])
        x = self.up1(x, f[0])
        x = self.up0(x, None)
        return {"dmg": self.head(x)}


class _ResBlock(nn.Module):
    """``ResBlock`` of upstream DamageFormer (unchanged)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class _SwinFeatures(nn.Module):
    """Upstream ``SwinTransformerFeatureExtractor``: outputs after every ``nn.Sequential`` of ``swin_t().features``
    (patch embedding, stage 1..4), NHWC; optional gradient checkpointing per layer."""

    def __init__(self, swin: nn.Module, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.swin_transformer = swin
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x: Tensor) -> list[Tensor]:
        maps: list[Tensor] = []
        for layer in self.swin_transformer.features:
            x = checkpoint(layer, x, use_reentrant=False) if self.grad_checkpoint and self.training else layer(x)
            if isinstance(layer, nn.Sequential):
                maps.append(x)
        return maps


class DamageFormerV2(nn.Module):
    """M2: DamageFormer (2x Swin-T + multi-level fusion) with outputs ``loc`` (2 classes) and ``dmg`` (4 classes)."""

    def __init__(self, encoder_weights: str | None = None, encoder_weights_sha256: str | None = None, grad_checkpoint: bool = False) -> None:
        super().__init__()
        from torchvision.models import swin_t

        self.encoder_1 = _SwinFeatures(swin_t(weights=None), grad_checkpoint)
        self.encoder_2 = _SwinFeatures(swin_t(weights=None), grad_checkpoint)
        self.weights_info: list[dict[str, Any]] = []
        if encoder_weights:
            for enc in (self.encoder_1, self.encoder_2):
                self.weights_info.append(load_encoder_weights(enc.swin_transformer, encoder_weights, encoder_weights_sha256))
        for enc in (self.encoder_1, self.encoder_2):
            # Upstream keeps swin_t's final norm and ImageNet classifier (never used by the forward pass). They stay in
            # the state_dict (key-compatible with upstream checkpoints) but are frozen, so DDP does not wait for
            # gradients that never arrive and AdamW leaves them untouched exactly as upstream (grad None -> skipped).
            for p in (*enc.swin_transformer.norm.parameters(), *enc.swin_transformer.head.parameters()):
                p.requires_grad_(False)
        self.fusion_layer_1 = _ResBlock(1440, 256, downsample=nn.Conv2d(1440, 256, kernel_size=1))
        self.fusion_layer_2 = _ResBlock(1440, 256, downsample=nn.Conv2d(1440, 256, kernel_size=1))
        self.fusion_layer_3 = _ResBlock(512, 256, downsample=nn.Conv2d(512, 256, kernel_size=1))
        self.clf_1 = nn.Conv2d(256, 2, kernel_size=1)
        self.clf_2 = nn.Conv2d(256, 4, kernel_size=1)

    @staticmethod
    def _pyramid(maps: list[Tensor]) -> Tensor:
        _, l1, l2, l3, top = (m.permute(0, 3, 1, 2) for m in maps)
        size = l1.shape[2:]
        up = [F.interpolate(t, size=size, mode="bilinear") for t in (top, l3, l2)]
        return torch.cat([*up, l1], dim=1)

    def forward(self, pre: Tensor, post: Tensor) -> dict[str, Tensor]:
        a, b = normalise_pair(pre, post)
        feat_1 = self._pyramid(self.encoder_1(a))
        feat_2 = self._pyramid(self.encoder_2(b))
        final_feat_1 = self.fusion_layer_1(feat_1)
        final_feat_2 = self.fusion_layer_3(torch.cat([final_feat_1, self.fusion_layer_2(feat_2)], dim=1))
        size = pre.shape[-2:]
        return {"loc": F.interpolate(self.clf_1(final_feat_1), size=size, mode="bilinear"),
                "dmg": F.interpolate(self.clf_2(final_feat_2), size=size, mode="bilinear")}


MODELS: dict[str, Callable[..., nn.Module]] = {"bright_unet": BrightUNetV2, "dual_r34_unet": DualResNet34UNet, "damageformer": DamageFormerV2}


def build_model(cfg: Mapping[str, Any]) -> nn.Module:
    """Model named ``cfg["model"]`` with its pretrained-encoder settings.

    Raises:
        ConfigMismatchError: unknown model, or pretrained weights given for the from-scratch baseline.
    """
    name = cfg.get("model", "bright_unet")
    if name not in MODELS:
        raise ConfigMismatchError(f"unknown model {name!r}; expected one of {sorted(MODELS)}", context={"model": name})
    if name == "bright_unet":
        if cfg.get("encoder_weights"):
            raise ConfigMismatchError("bright_unet (B-REDUCED) is trained from scratch; encoder_weights must be null", context={})
        return BrightUNetV2()
    kw: dict[str, Any] = {"encoder_weights": cfg.get("encoder_weights"), "encoder_weights_sha256": cfg.get("encoder_weights_sha256")}
    if name == "damageformer":
        kw["grad_checkpoint"] = bool(cfg.get("grad_checkpoint", False))
    return MODELS[name](**kw)


def loss_for(name: str, out: Mapping[str, Tensor], target: Tensor, lovasz_weight: float = 0.75) -> Tensor:
    """FP32 training loss of ``name`` (identical damage term for all models; aux term only where upstream has one).

    Damage term (all models): ``CE(dmg, ignore 255) + lovasz_weight * Lovasz(softmax(dmg))``. DamageFormer adds the
    upstream auxiliary building term ``CE(loc, ignore 255) + 0.5 * Lovasz(softmax(loc))`` on ``loc = (target > 0)``
    (255 kept), as in ``train_DamageFormer.py`` @59269142.
    """
    dmg = out["dmg"].float()
    loss = F.cross_entropy(dmg, target, ignore_index=255) + lovasz_weight * lovasz_softmax(F.softmax(dmg, dim=1), target, ignore=255)
    if name == "damageformer":
        loc_t = torch.where(target == 255, target, (target > 0).long())
        loc = out["loc"].float()
        loss = loss + F.cross_entropy(loc, loc_t, ignore_index=255) + 0.5 * lovasz_softmax(F.softmax(loc, dim=1), loc_t, ignore=255)
    return loss


def count_parameters(model: nn.Module) -> dict[str, int]:
    """``{"total", "trainable"}`` parameter counts."""
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
