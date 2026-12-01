"""Batched GPU augmentation of pre/post pairs (:class:`GpuPairAugment`) and its configuration.

Train mode, in this order (all randomness from one seeded ``torch.Generator`` on the target device;
every step draws its parameters for the WHOLE batch, so the generator advances identically whatever
is selected — :meth:`GpuPairAugment.state_dict` therefore resumes bit-exactly):

1. uint8 -> float32 / 255;
2. shared scale (pre, post, mask): p, s ~ U[min, max] about the image centre; images bilinear with zero
   padding, mask nearest with pixels from outside the image set to 255 (ignore);
3. misregistration of the POST image only: p, dx, dy ~ U[-max_shift_px, max_shift_px] (sub-pixel),
   rotation ~ U[-max_rot_deg, max_rot_deg], scale ~ U[scale_min, scale_max]; pre and mask untouched;
4. pre photometry (independent per sample): brightness, contrast, saturation, gamma (p); Gaussian blur (p);
   haze (p): 8x8 noise -> bicubic -> sigmoid(4(x-0.5)) * alpha_max blended with white;
5. post SAR radiometry, selected by ``sar_aug_mode`` (research protocol, gate G2):

   * ``legacy`` (default; every Stage 3-6 run): the [0, 1] value is treated as an AMPLITUDE: multiplicative
     speckle on intensity I = A^2 with Gamma(L, 1/L), L ~ U[looks] (deterministic Marsaglia-Tsang on tensors) (p);
     gain +-max_db applied as a multiplication (p); Gaussian blur (p). Kept bit-identical for backward compatibility.
   * ``physical_db``: the [0, 1] value is treated as a linear stretch of dB over ``sar_db_span`` dB (BRIGHT post is
     8-bit "amplitude pre-processed with the provider's method" — the scale is not documented, see
     ``dmgcd.data.sar_scale_probe``). Speckle multiplies the linear intensity, i.e. ADDS ``10·log10(G)/span`` with
     G ~ Gamma(L, 1/L); the gain ADDS ``gain_db/span``; the blur acts on the linear intensity ``10^(x·span/10)``
     (the unknown dB offset cancels in all three). Same parameter draws as legacy.
   * ``none``: no radiometric SAR augmentation (geometry - shared scale and misregistration - stays).
6. normalisation: pre with ImageNet mean/std (``use_imagenet_norm``) or ``stats.json``; post with
   ``stats.json``; outputs are ``channels_last``.

Eval mode runs steps 1 and 6 only. The deterministic building blocks used by Stage 5 robustness tests are
public: :func:`apply_post_shift`, :func:`apply_speckle`, :func:`apply_haze`, :func:`apply_gamma`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dmgcd.config import load_yaml_config
from dmgcd.errors import ConfigMismatchError

__all__ = [
    "SAR_AUG_MODES",
    "apply_speckle_db",
    "apply_gain_db",
    "gaussian_blur_linear_db",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SamplerCfg",
    "CpuGeomCfg",
    "ScaleCfg",
    "MisregCfg",
    "PhotometricCfg",
    "BlurCfg",
    "HazeCfg",
    "SpeckleCfg",
    "GainCfg",
    "LoaderCfg",
    "AugConfig",
    "load_aug_config",
    "normalization_from_stats",
    "pixel_affine_to_theta",
    "warp_images",
    "warp_mask",
    "gaussian_blur",
    "sample_gamma",
    "apply_post_shift",
    "apply_speckle",
    "apply_haze",
    "apply_gamma",
    "GpuPairAugment",
]

SAR_AUG_MODES = ("legacy", "physical_db", "none")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IGNORE_INDEX = 255


def _check_prob(name: str, p: float, problems: list[str]) -> None:
    if not 0.0 <= p <= 1.0:
        problems.append(f"{name}.p must be in [0, 1], got {p}")


def _check_range(name: str, rng: tuple[float, float], problems: list[str], *, lo_min: float | None = None) -> None:
    lo, hi = rng
    if lo > hi:
        problems.append(f"{name} range must satisfy lo <= hi, got {list(rng)}")
    if lo_min is not None and lo < lo_min:
        problems.append(f"{name} lower bound must be >= {lo_min}, got {lo}")


def _raise(problems: list[str], what: str) -> None:
    if problems:
        raise ConfigMismatchError(f"invalid {what}: " + "; ".join(problems), context={"problems": problems})


@dataclass
class SamplerCfg:
    """Tile weights ``w = base + alpha_damage * 1[px_2 + px_3 > 0]``, base by building presence."""

    base_empty: float = 0.2
    base_bldg: float = 1.0
    alpha_damage: float = 2.0
    chunk: int = 65536

    def __post_init__(self) -> None:
        problems = []
        if self.base_empty <= 0 or self.base_bldg <= 0 or self.alpha_damage < 0:
            problems.append("base_empty and base_bldg must be > 0, alpha_damage >= 0")
        if self.chunk <= 0:
            problems.append(f"chunk must be > 0, got {self.chunk}")
        _raise(problems, "sampler config")


@dataclass
class CpuGeomCfg:
    """Shared flips / rot90 in the DataLoader workers (no interpolation)."""

    p_hflip: float = 0.5
    p_vflip: float = 0.5
    rot90: bool = True

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("cpu_geom.p_hflip", self.p_hflip, problems)
        _check_prob("cpu_geom.p_vflip", self.p_vflip, problems)
        _raise(problems, "cpu_geom config")


@dataclass
class ScaleCfg:
    """Shared random scale (pre, post, mask)."""

    p: float = 0.5
    min: float = 0.8
    max: float = 1.25

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("scale", self.p, problems)
        _check_range("scale", (self.min, self.max), problems, lo_min=1e-3)
        _raise(problems, "scale config")


@dataclass
class MisregCfg:
    """Post-only co-registration error."""

    p: float = 0.8
    max_shift_px: float = 4.0
    max_rot_deg: float = 1.0
    scale_min: float = 0.99
    scale_max: float = 1.01

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("misreg", self.p, problems)
        if self.max_shift_px < 0 or self.max_rot_deg < 0:
            problems.append("misreg.max_shift_px and max_rot_deg must be >= 0")
        _check_range("misreg.scale", (self.scale_min, self.scale_max), problems, lo_min=1e-3)
        _raise(problems, "misreg config")


@dataclass
class PhotometricCfg:
    """Pre colour jitter (one probability for the group)."""

    p: float = 0.8
    brightness: tuple[float, float] = (0.75, 1.25)
    contrast: tuple[float, float] = (0.75, 1.25)
    gamma: tuple[float, float] = (0.7, 1.5)
    saturation: tuple[float, float] = (0.7, 1.3)

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("photometric", self.p, problems)
        for name in ("brightness", "contrast", "gamma", "saturation"):
            _check_range(f"photometric.{name}", getattr(self, name), problems, lo_min=0.0)
        if self.gamma[0] <= 0:
            problems.append("photometric.gamma must be > 0")
        _raise(problems, "photometric config")


@dataclass
class BlurCfg:
    """Gaussian blur with sigma in pixels."""

    p: float = 0.2
    sigma: tuple[float, float] = (0.3, 1.2)

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("blur", self.p, problems)
        _check_range("blur.sigma", self.sigma, problems, lo_min=1e-3)
        _raise(problems, "blur config")


@dataclass
class HazeCfg:
    """Low-frequency haze blended with white."""

    p: float = 0.3
    alpha_max: float = 0.6
    grid: int = 8

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("haze", self.p, problems)
        if not 0.0 <= self.alpha_max <= 1.0 or self.grid < 2:
            problems.append("haze.alpha_max must be in [0, 1] and grid >= 2")
        _raise(problems, "haze config")


@dataclass
class SpeckleCfg:
    """Multiplicative speckle with ``looks`` ~ U[lo, hi] (>= 1)."""

    p: float = 0.5
    looks: tuple[float, float] = (1.0, 4.0)

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("speckle", self.p, problems)
        _check_range("speckle.looks", self.looks, problems, lo_min=1.0)
        _raise(problems, "speckle config")


@dataclass
class GainCfg:
    """SAR amplitude gain in dB."""

    p: float = 0.5
    max_db: float = 2.0

    def __post_init__(self) -> None:
        problems: list[str] = []
        _check_prob("sar_gain", self.p, problems)
        if self.max_db < 0:
            problems.append("sar_gain.max_db must be >= 0")
        _raise(problems, "sar_gain config")


@dataclass
class LoaderCfg:
    """DataLoader sizes (``num_workers: null`` -> derived from the CPU count)."""

    batch_size: int = 8
    eval_batch_size: int = 8
    num_workers: int | None = None
    prefetch_factor: int = 4
    tile_size: int = 512

    def __post_init__(self) -> None:
        problems = []
        if self.batch_size <= 0 or self.eval_batch_size <= 0 or self.prefetch_factor <= 0 or self.tile_size <= 0:
            problems.append("batch sizes, prefetch_factor and tile_size must be > 0")
        if self.num_workers is not None and self.num_workers < 0:
            problems.append(f"num_workers must be >= 0 or null, got {self.num_workers}")
        _raise(problems, "loader config")


@dataclass
class AugConfig:
    """Schema of ``configs/aug.yaml``."""

    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    cpu_geom: CpuGeomCfg = field(default_factory=CpuGeomCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)
    misreg: MisregCfg = field(default_factory=MisregCfg)
    photometric: PhotometricCfg = field(default_factory=PhotometricCfg)
    blur: BlurCfg = field(default_factory=BlurCfg)
    haze: HazeCfg = field(default_factory=HazeCfg)
    speckle: SpeckleCfg = field(default_factory=SpeckleCfg)
    sar_gain: GainCfg = field(default_factory=GainCfg)
    sar_blur: BlurCfg = field(default_factory=lambda: BlurCfg(p=0.1))
    use_imagenet_norm: bool = True
    loader: LoaderCfg = field(default_factory=LoaderCfg)
    # research protocol (gate G2); absent from configs/aug.yaml, so existing runs keep the legacy radiometry
    sar_aug_mode: str = "legacy"
    sar_db_span: float = 30.0

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.sar_aug_mode not in SAR_AUG_MODES:
            problems.append(f"sar_aug_mode must be one of {list(SAR_AUG_MODES)}, got {self.sar_aug_mode!r}")
        if not (math.isfinite(self.sar_db_span) and self.sar_db_span > 0):
            problems.append(f"sar_db_span must be a positive number of dB, got {self.sar_db_span}")
        _raise(problems, "aug config")


def load_aug_config(path: Path) -> AugConfig:
    """Load and validate ``configs/aug.yaml`` (supports ``base:``).

    Raises:
        ConfigMismatchError: unknown key, wrong type or invalid value.
    """
    return load_yaml_config(Path(path), AugConfig)


def normalization_from_stats(stats: Mapping[str, Any], use_imagenet_norm: bool) -> dict[str, tuple[float, ...]]:
    """Mean/std in [0, 1] units for pre (3) and post (1) from a ``stats.json`` dict.

    ``stats.json`` written by tiling is in uint8 units (``"scale": "uint8 [0, 255]"``) and is divided by 255.

    Raises:
        ConfigMismatchError: missing or malformed entries, non-positive std.
    """
    try:
        div = 255.0 if str(stats.get("scale", "uint8")).startswith("uint8") else 1.0
        opt_mean = tuple(float(v) / div for v in stats["optical"]["mean"])
        opt_std = tuple(float(v) / div for v in stats["optical"]["std"])
        sar_mean = tuple(float(v) / div for v in stats["sar"]["mean"])
        sar_std = tuple(float(v) / div for v in stats["sar"]["std"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigMismatchError(f"malformed stats.json: {exc}", context={"keys": sorted(stats)}) from exc
    if len(opt_mean) != 3 or len(opt_std) != 3 or len(sar_mean) != 1 or len(sar_std) != 1:
        raise ConfigMismatchError("stats.json needs 3 optical and 1 SAR channel(s)", context={"stats": dict(stats)})
    if min(opt_std + sar_std) <= 0:
        raise ConfigMismatchError("stats.json std must be > 0", context={"stats": dict(stats)})
    pre_mean, pre_std = (IMAGENET_MEAN, IMAGENET_STD) if use_imagenet_norm else (opt_mean, opt_std)
    return {"pre_mean": pre_mean, "pre_std": pre_std, "post_mean": sar_mean, "post_std": sar_std}


# ----------------------------------------------------------------------------------- geometry
def pixel_affine_to_theta(a: Tensor, t: Tensor, height: int, width: int) -> Tensor:
    """Convert a pixel-space sampling map ``x_in = A x_out + t`` (pixel centres) to an ``affine_grid`` theta.

    Uses the ``align_corners=False`` convention (pixel ``x`` has normalised coordinate ``(2x+1)/W - 1``).

    Args:
        a: ``(B, 2, 2)``; t: ``(B, 2)``; coordinates are ``(x, y)``.

    Returns:
        ``(B, 2, 3)`` theta.
    """
    s = torch.tensor([width / 2.0, height / 2.0], dtype=a.dtype, device=a.device)
    c = torch.tensor([(width - 1) / 2.0, (height - 1) / 2.0], dtype=a.dtype, device=a.device)
    a_n = a * s.view(1, 1, 2) / s.view(1, 2, 1)  # S^-1 A S
    t_n = (torch.einsum("bij,j->bi", a, c) + t - c) / s
    return torch.cat([a_n, t_n.unsqueeze(-1)], dim=-1)


def warp_images(x: Tensor, theta: Tensor) -> Tensor:
    """Bilinear warp with zero padding (``align_corners=False``)."""
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def warp_mask(mask: Tensor, theta: Tensor) -> Tensor:
    """Nearest-neighbour warp of an int mask ``(B, H, W)``; pixels sampled from outside become 255."""
    m = mask.unsqueeze(1).to(torch.float32)
    grid = F.affine_grid(theta, list(m.shape), align_corners=False)
    warped = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    valid = F.grid_sample(torch.ones_like(m), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    out = warped.squeeze(1).round().to(mask.dtype)
    out[valid.squeeze(1) < 0.5] = IGNORE_INDEX
    return out


def _as_batch(v: float | Tensor, b: int, ref: Tensor) -> Tensor:
    if isinstance(v, Tensor):
        out = v.to(device=ref.device, dtype=torch.float32).reshape(-1)
        if out.numel() == 1:
            out = out.expand(b)
        if out.numel() != b:
            raise ValueError(f"per-sample parameter has {out.numel()} values for a batch of {b}")
        return out
    return torch.full((b,), float(v), device=ref.device, dtype=torch.float32)


def _shift_rot_scale_theta(dx: Tensor, dy: Tensor, rot_deg: Tensor, scale: Tensor, height: int, width: int) -> Tensor:
    """Theta that moves content by ``(dx, dy)`` px, rotates by ``rot_deg`` and scales about the image centre."""
    r = torch.deg2rad(rot_deg)
    cos, sin = torch.cos(r), torch.sin(r)
    # forward map p' = s R (p - c) + c + d  ->  sampling map p = R^T (p' - c - d) / s + c
    a = torch.stack([torch.stack([cos, sin], -1), torch.stack([-sin, cos], -1)], dim=-2) / scale.view(-1, 1, 1)
    c = torch.tensor([(width - 1) / 2.0, (height - 1) / 2.0], device=dx.device, dtype=torch.float32)
    d = torch.stack([dx, dy], dim=-1)
    t = c.view(1, 2) - torch.einsum("bij,bj->bi", a, c.view(1, 2) + d)
    return pixel_affine_to_theta(a, t, height, width)


def apply_post_shift(post: Tensor, dx: float | Tensor, dy: float | Tensor) -> Tensor:
    """Move the content of ``post`` ``(B, C, H, W)`` by ``(dx, dy)`` pixels (right/down), bilinear, zero fill."""
    b, _, h, w = post.shape
    zeros = torch.zeros(b, device=post.device)
    theta = _shift_rot_scale_theta(_as_batch(dx, b, post), _as_batch(dy, b, post), zeros, torch.ones(b, device=post.device), h, w)
    return warp_images(post, theta)


# --------------------------------------------------------------------------------- photometry
def gaussian_blur(x: Tensor, sigma: Tensor) -> Tensor:
    """Separable Gaussian blur of ``(B, C, H, W)`` with a per-sample ``sigma`` ``(B,)`` (reflect padding)."""
    b, ch, h, w = x.shape
    radius = max(1, int(math.ceil(3.0 * float(sigma.max()))))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(coords.view(1, -1) ** 2) / (2.0 * sigma.view(-1, 1).to(torch.float32) ** 2))
    k = k / k.sum(dim=1, keepdim=True)
    weight = k.repeat_interleave(ch, dim=0)  # (B*C, K)
    y = x.reshape(1, b * ch, h, w)
    y = F.conv2d(F.pad(y, (radius, radius, 0, 0), mode="reflect"), weight.view(b * ch, 1, 1, -1), groups=b * ch)
    y = F.conv2d(F.pad(y, (0, 0, radius, radius), mode="reflect"), weight.view(b * ch, 1, -1, 1), groups=b * ch)
    return y.reshape(b, ch, h, w)


def apply_gamma(pre: Tensor, gamma: float | Tensor) -> Tensor:
    """``pre ** gamma`` per sample on a [0, 1] image ``(B, C, H, W)``."""
    g = _as_batch(gamma, pre.shape[0], pre).view(-1, 1, 1, 1)
    return pre.clamp(0.0, 1.0) ** g


def apply_haze(pre: Tensor, alpha: float | Tensor, generator: torch.Generator, grid: int = 8) -> Tensor:
    """Blend ``pre`` ``(B, 3, H, W)`` with white through a smooth random map ``sigmoid(4(u-0.5)) * alpha``.

    ``u`` is ``grid x grid`` uniform noise upsampled bicubically; ``alpha`` is a float or ``(B,)`` tensor.
    """
    b, _, h, w = pre.shape
    noise = torch.rand(b, 1, grid, grid, generator=generator, device=pre.device)
    up = F.interpolate(noise, size=(h, w), mode="bicubic", align_corners=False)
    m = torch.sigmoid(4.0 * (up - 0.5)) * _as_batch(alpha, b, pre).view(-1, 1, 1, 1)
    return (pre * (1.0 - m) + m).clamp(0.0, 1.0)


def sample_gamma(shape: Tensor, generator: torch.Generator, max_iter: int = 64) -> Tensor:
    """Gamma(shape, 1) samples (``shape >= 1``) by Marsaglia-Tsang rejection on tensors with ``generator``.

    Deterministic for a given generator state.

    Raises:
        ValueError: a shape parameter < 1.
        RuntimeError: rejection did not converge within ``max_iter`` rounds (acceptance is > 95 %).
    """
    if bool((shape < 1.0).any()):
        raise ValueError("sample_gamma supports shape >= 1 only (speckle looks >= 1)")
    k = shape.to(torch.float32)
    d = k - 1.0 / 3.0
    c = 1.0 / torch.sqrt(9.0 * d)
    out = torch.empty_like(k)
    todo = torch.ones_like(k, dtype=torch.bool)
    for _ in range(max_iter):
        idx = todo.nonzero(as_tuple=True)
        n = idx[0].numel()
        if n == 0:
            return out
        dd, cc = d[idx], c[idx]
        x = torch.randn(n, generator=generator, device=k.device)
        u = torch.rand(n, generator=generator, device=k.device)
        v = (1.0 + cc * x) ** 3
        ok = (v > 0) & (torch.log(u.clamp_min(1e-30)) < 0.5 * x * x + dd - dd * v + dd * torch.log(v.clamp_min(1e-30)))
        sel = tuple(i[ok] for i in idx)
        out[sel] = (dd * v)[ok]
        todo[sel] = False
    if bool(todo.any()):
        raise RuntimeError(f"sample_gamma: {int(todo.sum())} sample(s) not accepted after {max_iter} rounds")
    return out


def apply_speckle(post: Tensor, looks: float | Tensor, generator: torch.Generator) -> Tensor:
    """Multiplicative speckle on a [0, 1] amplitude image: ``A' = sqrt(A^2 * Gamma(L, 1/L))``, clamped."""
    b = post.shape[0]
    big_l = _as_batch(looks, b, post).view(-1, *([1] * (post.dim() - 1))).expand_as(post)
    g = sample_gamma(big_l.contiguous(), generator) / big_l
    return torch.sqrt(post.clamp(0.0, 1.0) ** 2 * g).clamp(0.0, 1.0)


def apply_speckle_db(post: Tensor, looks: float | Tensor, generator: torch.Generator, span_db: float) -> Tensor:
    """Speckle for a [0, 1] image that linearly encodes ``span_db`` dB: ``x' = x + 10·log10(G) / span``, G ~ Gamma(L, 1/L).

    Multiplying the linear intensity by G is an addition in dB; the result is clamped to [0, 1]. Draws exactly the same
    random numbers as :func:`apply_speckle` for the same generator state.
    """
    b = post.shape[0]
    big_l = _as_batch(looks, b, post).view(-1, *([1] * (post.dim() - 1))).expand_as(post)
    g = sample_gamma(big_l.contiguous(), generator) / big_l
    return (post + 10.0 * torch.log10(g.clamp_min(1e-12)) / float(span_db)).clamp(0.0, 1.0)


def apply_gain_db(post: Tensor, gain_db: float | Tensor, span_db: float) -> Tensor:
    """Radiometric gain in dB for a [0, 1] image encoding ``span_db`` dB: ``x' = x + gain_db / span`` (clamped)."""
    g = _as_batch(gain_db, post.shape[0], post).view(-1, *([1] * (post.dim() - 1)))
    return (post + g / float(span_db)).clamp(0.0, 1.0)


def gaussian_blur_linear_db(post: Tensor, sigma: Tensor, span_db: float) -> Tensor:
    """Gaussian blur of the LINEAR intensity of a [0, 1] dB-encoded image (``10^(x·span/10)``), back to [0, 1] dB units."""
    span = float(span_db)
    lin = torch.pow(10.0, post * span / 10.0)
    return (10.0 * torch.log10(gaussian_blur(lin, sigma).clamp_min(1e-12)) / span).clamp(0.0, 1.0)


def _gray(x: Tensor) -> Tensor:
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


# -------------------------------------------------------------------------------------- module
class GpuPairAugment(nn.Module):
    """Batched pair augmentation on the training device (see the module docstring for the steps).

    Args:
        cfg: augmentation configuration.
        stats: ``stats.json`` content (normalisation of post, and of pre when ``use_imagenet_norm`` is False).
        use_imagenet_norm: normalise pre with ImageNet statistics.
        seed: generator seed.
        device: target device (the generator lives there).
    """

    def __init__(self, cfg: AugConfig, stats: Mapping[str, Any], use_imagenet_norm: bool, seed: int, device: str | torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.seed = int(seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)
        norm = normalization_from_stats(stats, use_imagenet_norm)
        self.register_buffer("pre_mean", torch.tensor(norm["pre_mean"], device=self.device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pre_std", torch.tensor(norm["pre_std"], device=self.device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("post_mean", torch.tensor(norm["post_mean"], device=self.device).view(1, 1, 1, 1), persistent=False)
        self.register_buffer("post_std", torch.tensor(norm["post_std"], device=self.device).view(1, 1, 1, 1), persistent=False)

    # ----- resume support: the generator state travels inside state_dict()
    def get_extra_state(self) -> dict[str, Any]:
        """Generator state and seed (stored under ``_extra_state`` in ``state_dict``)."""
        return {"rng_state": self.generator.get_state(), "seed": self.seed}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore the generator state saved by :meth:`get_extra_state`."""
        self.generator.set_state(state["rng_state"])
        self.seed = int(state["seed"])

    # ----- random helpers (always draw for the whole batch)
    def _u(self, b: int, lo: float, hi: float) -> Tensor:
        return lo + (hi - lo) * torch.rand(b, generator=self.generator, device=self.device)

    def _p(self, b: int, p: float) -> Tensor:
        return torch.rand(b, generator=self.generator, device=self.device) < p

    def _normalize(self, pre: Tensor, post: Tensor) -> tuple[Tensor, Tensor]:
        pre_n = ((pre - self.pre_mean) / self.pre_std).contiguous(memory_format=torch.channels_last)
        post_n = ((post - self.post_mean) / self.post_std).contiguous(memory_format=torch.channels_last)
        return pre_n, post_n

    @torch.no_grad()
    def forward(self, batch: Mapping[str, Any], train: bool) -> dict[str, Any]:
        """Augment (train) or only convert + normalise (eval) a batch already on ``device``.

        Args:
            batch: ``pre`` uint8 ``(B,3,H,W)``, ``post`` uint8 ``(B,1,H,W)``, ``mask`` int64 ``(B,H,W)``;
                other keys (e.g. ``meta``) are passed through.
            train: apply steps 2-5.

        Returns:
            dict with float32 ``pre``/``post`` (normalised, channels_last), int64 ``mask``, ``aug_params``
            (per-sample tensors) and the passed-through keys.
        """
        pre_u8, post_u8, mask = batch["pre"], batch["post"], batch["mask"]
        if pre_u8.dtype != torch.uint8 or post_u8.dtype != torch.uint8 or mask.dtype != torch.int64:
            raise TypeError(f"expected uint8 pre/post and int64 mask, got {pre_u8.dtype}, {post_u8.dtype}, {mask.dtype}")
        pre = pre_u8.to(self.device, torch.float32) / 255.0
        post = post_u8.to(self.device, torch.float32) / 255.0
        mask = mask.to(self.device)
        b, _, h, w = pre.shape
        params: dict[str, Tensor] = {}
        if train:
            pre, post, mask = self._scale(pre, post, mask, params)
            post = self._misreg(post, params)
            pre = self._photometric(pre, params)
            post = self._sar(post, params)
        else:
            params["identity"] = torch.ones(b, device=self.device)
        pre_n, post_n = self._normalize(pre, post)
        out = {k: v for k, v in batch.items() if k not in ("pre", "post", "mask")}
        out.update(pre=pre_n, post=post_n, mask=mask, aug_params=params)
        return out

    # ----- steps
    def _scale(self, pre: Tensor, post: Tensor, mask: Tensor, params: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        c = self.cfg.scale
        b, _, h, w = pre.shape
        on = self._p(b, c.p)
        s = self._u(b, c.min, c.max)
        s = torch.where(on, s, torch.ones_like(s))
        params["scale"] = s
        idx = on.nonzero(as_tuple=True)[0]
        if idx.numel():
            zeros = torch.zeros(idx.numel(), device=self.device)
            theta = _shift_rot_scale_theta(zeros, zeros, zeros, s[idx], h, w)
            pre = pre.clone()
            post = post.clone()
            mask = mask.clone()
            pre[idx] = warp_images(pre[idx], theta)
            post[idx] = warp_images(post[idx], theta)
            mask[idx] = warp_mask(mask[idx], theta)
        return pre, post, mask

    def _misreg(self, post: Tensor, params: dict[str, Tensor]) -> Tensor:
        c = self.cfg.misreg
        b, _, h, w = post.shape
        on = self._p(b, c.p)
        dx = self._u(b, -c.max_shift_px, c.max_shift_px)
        dy = self._u(b, -c.max_shift_px, c.max_shift_px)
        rot = self._u(b, -c.max_rot_deg, c.max_rot_deg)
        sc = self._u(b, c.scale_min, c.scale_max)
        zero, one = torch.zeros_like(dx), torch.ones_like(dx)
        dx, dy, rot, sc = (torch.where(on, v, z) for v, z in ((dx, zero), (dy, zero), (rot, zero), (sc, one)))
        params.update(dx=dx, dy=dy, rot_deg=rot, misreg_scale=sc)
        idx = on.nonzero(as_tuple=True)[0]
        if idx.numel():
            theta = _shift_rot_scale_theta(dx[idx], dy[idx], rot[idx], sc[idx], h, w)
            post = post.clone()
            post[idx] = warp_images(post[idx], theta)
        return post

    def _photometric(self, pre: Tensor, params: dict[str, Tensor]) -> Tensor:
        pc, bc, hc = self.cfg.photometric, self.cfg.blur, self.cfg.haze
        b = pre.shape[0]
        on = self._p(b, pc.p)
        bright = self._u(b, *pc.brightness)
        contrast = self._u(b, *pc.contrast)
        sat = self._u(b, *pc.saturation)
        gamma = self._u(b, *pc.gamma)
        blur_on = self._p(b, bc.p)
        sigma = self._u(b, *bc.sigma)
        haze_on = self._p(b, hc.p)
        haze_noise = torch.rand(b, 1, hc.grid, hc.grid, generator=self.generator, device=self.device)
        one = torch.ones_like(bright)
        bright, contrast, sat, gamma = (torch.where(on, v, one) for v in (bright, contrast, sat, gamma))
        params.update(brightness=bright, contrast=contrast, saturation=sat, gamma=gamma,
                      blur_sigma=torch.where(blur_on, sigma, torch.zeros_like(sigma)),
                      haze_alpha=torch.where(haze_on, torch.full_like(sigma, hc.alpha_max), torch.zeros_like(sigma)))
        x = pre.clone()  # samples that are not selected stay bit-identical
        idx = on.nonzero(as_tuple=True)[0]
        if idx.numel():
            y = x[idx] * bright[idx].view(-1, 1, 1, 1)
            mean = _gray(y).mean(dim=(1, 2, 3), keepdim=True)
            y = (y - mean) * contrast[idx].view(-1, 1, 1, 1) + mean
            g = _gray(y)
            y = (g + (y - g) * sat[idx].view(-1, 1, 1, 1)).clamp(0.0, 1.0)
            x[idx] = apply_gamma(y, gamma[idx])
        idx = blur_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            x[idx] = gaussian_blur(x[idx], sigma[idx]).clamp(0.0, 1.0)
        idx = haze_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            h, w = x.shape[-2:]
            up = F.interpolate(haze_noise[idx], size=(h, w), mode="bicubic", align_corners=False)
            m = torch.sigmoid(4.0 * (up - 0.5)) * hc.alpha_max
            x[idx] = (x[idx] * (1.0 - m) + m).clamp(0.0, 1.0)
        return x

    def _sar(self, post: Tensor, params: dict[str, Tensor]) -> Tensor:
        sc, gc, bc = self.cfg.speckle, self.cfg.sar_gain, self.cfg.sar_blur
        b = post.shape[0]
        if self.cfg.sar_aug_mode == "none":
            zero = torch.zeros(b, device=post.device)
            params.update(speckle_looks=zero, sar_gain_db=zero.clone(), sar_blur_sigma=zero.clone())
            return post
        if self.cfg.sar_aug_mode == "physical_db":
            return self._sar_physical_db(post, params)
        sp_on = self._p(b, sc.p)
        looks = self._u(b, *sc.looks)
        gain_on = self._p(b, gc.p)
        gain_db = self._u(b, -gc.max_db, gc.max_db)
        blur_on = self._p(b, bc.p)
        sigma = self._u(b, *bc.sigma)
        # speckle draws per-pixel randomness for the whole batch (fixed generator consumption)
        speckled = apply_speckle(post, looks, self.generator)
        x = torch.where(sp_on.view(-1, 1, 1, 1), speckled, post)  # unselected samples bit-identical
        gain_db = torch.where(gain_on, gain_db, torch.zeros_like(gain_db))
        idx = gain_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            x[idx] = (x[idx] * (10.0 ** (gain_db[idx] / 20.0)).view(-1, 1, 1, 1)).clamp(0.0, 1.0)
        idx = blur_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            x[idx] = gaussian_blur(x[idx], sigma[idx]).clamp(0.0, 1.0)
        params.update(speckle_looks=torch.where(sp_on, looks, torch.zeros_like(looks)), sar_gain_db=gain_db,
                      sar_blur_sigma=torch.where(blur_on, sigma, torch.zeros_like(sigma)))
        return x

    def _sar_physical_db(self, post: Tensor, params: dict[str, Tensor]) -> Tensor:
        """``sar_aug_mode: physical_db`` — same draws and selection as legacy, radiometry in the dB domain."""
        sc, gc, bc = self.cfg.speckle, self.cfg.sar_gain, self.cfg.sar_blur
        span = float(self.cfg.sar_db_span)
        b = post.shape[0]
        sp_on = self._p(b, sc.p)
        looks = self._u(b, *sc.looks)
        gain_on = self._p(b, gc.p)
        gain_db = self._u(b, -gc.max_db, gc.max_db)
        blur_on = self._p(b, bc.p)
        sigma = self._u(b, *bc.sigma)
        speckled = apply_speckle_db(post, looks, self.generator, span)
        x = torch.where(sp_on.view(-1, 1, 1, 1), speckled, post)
        gain_db = torch.where(gain_on, gain_db, torch.zeros_like(gain_db))
        idx = gain_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            x[idx] = apply_gain_db(x[idx], gain_db[idx], span)
        idx = blur_on.nonzero(as_tuple=True)[0]
        if idx.numel():
            x[idx] = gaussian_blur_linear_db(x[idx], sigma[idx], span)
        params.update(speckle_looks=torch.where(sp_on, looks, torch.zeros_like(looks)), sar_gain_db=gain_db,
                      sar_blur_sigma=torch.where(blur_on, sigma, torch.zeros_like(sigma)))
        return x
