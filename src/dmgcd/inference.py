"""Shared inference for Stage 5 (eval, calibration, error gallery, stress, codec check).

:class:`RunModel` rebuilds the model of a finished run from a checkpoint (``best.pt`` = the checkpoint chosen on
``val_iid``, or ``last.pt``) with the same guards as :mod:`dmgcd.evaluate_run`: ``best_split == "val_iid"``
(otherwise ResumeError 6 — an OOD result without a fair checkpoint choice is void), the license track for
evaluation, ``ood_ext`` only with ``allow_restricted_eval`` (LicenseTrackError 4) and the tile manifest the run
was trained on (sha256 in ``derived.json``, otherwise ResumeError 6).

Prediction (contract of Stage 5): ``0`` where ``σ(loc) < τ``, otherwise ``argmax(dmg) + 1``. Probabilities are
always FP32 (logits ``.float()`` before sigmoid/softmax); the forward pass runs under FP16 autocast on CUDA
(precision lock), plain FP32 on the CPU.

* Temperature: ``loc / T_loc`` and ``dmg / T_dmg`` (``temperature.json`` of :mod:`dmgcd.calibration`).
* TTA: identity, horizontal flip, vertical flip, rot180; probabilities are averaged after undoing the transform.
* :func:`pixel_confidence`: the 4-class predictive distribution ``p0 = 1 - q``, ``p_k = q · softmax_k``
  (``q = σ(loc)``) -> top-1 confidence and entropy (nats) per pixel.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from dmgcd.checkpoint import load_checkpoint
from dmgcd.config import dataclass_from_dict
from dmgcd.data.augmentations import GpuPairAugment, load_aug_config
from dmgcd.data.dataset import BrightTileDataset
from dmgcd.data.loaders import _loader_kwargs, resolve_num_workers, to_device
from dmgcd.errors import ConfigMismatchError, EnvironmentPreconditionError, LicenseTrackError, ResumeError
from dmgcd.io_utils import sha256_file
from dmgcd.licenses import validate_track
from dmgcd.models.registry import build_model
from dmgcd.precision import load_precision_lock

__all__ = [
    "TTA_TRANSFORMS",
    "Temperature",
    "load_temperature",
    "resolve_device",
    "apply_tta",
    "probs_from_logits",
    "predict_from_probs",
    "pixel_confidence",
    "RunModel",
    "parse_run_name",
    "tile_bounds_from_row",
]

log = logging.getLogger(__name__)

TTA_TRANSFORMS = ("identity", "flip_h", "flip_v", "rot180")
_FLIP_DIMS = {"identity": (), "flip_h": (-1,), "flip_v": (-2,), "rot180": (-2, -1)}
T_RANGE = (0.05, 20.0)


@dataclass(frozen=True)
class Temperature:
    """Temperatures of the two heads (1.0 = uncalibrated)."""

    T_dmg: float = 1.0
    T_loc: float = 1.0

    def __post_init__(self) -> None:
        for name in ("T_dmg", "T_loc"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0):
                raise ConfigMismatchError(f"temperature {name} must be a positive finite number, got {v}", context={name: v})

    @property
    def is_identity(self) -> bool:
        """Both temperatures equal 1."""
        return self.T_dmg == 1.0 and self.T_loc == 1.0


def load_temperature(path: Path | None) -> Temperature:
    """``temperature.json`` (keys ``T_dmg``, ``T_loc``) -> :class:`Temperature`; ``None`` -> identity.

    Raises:
        ConfigMismatchError: file missing or keys missing / invalid.
    """
    if path is None:
        return Temperature()
    p = Path(path)
    if not p.is_file():
        raise ConfigMismatchError(f"temperature file not found: {p}", context={"path": str(p)})
    data = json.loads(p.read_text(encoding="utf-8"))
    try:
        return Temperature(T_dmg=float(data["T_dmg"]), T_loc=float(data["T_loc"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigMismatchError(f"{p}: needs numeric T_dmg and T_loc ({exc})", context={"path": str(p), "keys": sorted(data)}) from exc


def resolve_device(arg: str) -> torch.device:
    """``auto`` (CUDA if available), ``cpu`` or ``cuda:N``.

    Raises:
        EnvironmentPreconditionError: CUDA requested but not available, or an unknown value (exit 2).
    """
    if arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if arg.startswith("cuda") and not torch.cuda.is_available():
        raise EnvironmentPreconditionError(f"--device {arg} but CUDA is not available", context={"device": arg})
    if not (arg == "cpu" or arg.startswith("cuda")):
        raise EnvironmentPreconditionError(f"--device must be auto, cpu or cuda:N, got {arg!r}", context={"device": arg})
    return torch.device(arg)


def apply_tta(x: Tensor, name: str) -> Tensor:
    """Apply (or undo — all four are involutions) the TTA transform ``name`` on the last two dims."""
    if name not in _FLIP_DIMS:
        raise ValueError(f"unknown TTA transform {name!r}; known: {TTA_TRANSFORMS}")
    dims = _FLIP_DIMS[name]
    return torch.flip(x, dims) if dims else x


def probs_from_logits(loc: Tensor, dmg: Tensor, temperature: Temperature = Temperature()) -> tuple[Tensor, Tensor]:
    """``(σ(loc / T_loc) (B, H, W), softmax(dmg / T_dmg) (B, 3, H, W))`` in FP32.

    ``loc`` may be ``(B, 1, H, W)`` or ``(B, H, W)``.
    """
    loc = loc.float()
    if loc.ndim == 4:
        loc = loc[:, 0]
    q = torch.sigmoid(loc / temperature.T_loc)
    s = torch.softmax(dmg.float() / temperature.T_dmg, dim=1)
    return q, s


def predict_from_probs(q: Tensor, s: Tensor, tau: float = 0.5) -> Tensor:
    """Class map int64 ``(B, H, W)``: 0 where ``q < τ``, else ``argmax(s) + 1``."""
    dmg = s.argmax(dim=1) + 1
    return torch.where(q < tau, torch.zeros_like(dmg), dmg)


def pixel_confidence(q: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """Top-1 confidence and entropy (nats) of the 4-class distribution ``(1 - q, q·s_1, q·s_2, q·s_3)``."""
    p = torch.cat([(1.0 - q).unsqueeze(1), q.unsqueeze(1) * s], dim=1).clamp_min(0.0)
    conf = p.max(dim=1).values
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1)
    return conf, ent


def parse_run_name(name: str) -> tuple[str, int | None]:
    """``"A_r34_s2"`` -> ``("A_r34", 2)``; a name without ``_s<seed>`` -> ``(name, None)``."""
    head, sep, tail = name.rpartition("_s")
    if sep and tail.isdigit():
        return head, int(tail)
    return name, None


class RunModel:
    """Model, normalisation and data access of one checkpoint of a run.

    Args:
        run_dir: run directory (``best.pt`` / ``last.pt``, ``derived.json``).
        checkpoint: ``"best"`` or ``"last"``.
        device: inference device.
        tiles_root: tiles directory if it moved since training (manifest / stats / splits follow it).
        num_workers, batch_size: loader overrides (default: the run's ``aug.yaml``).
        procs_per_node: processes sharing the node's CPUs (worker count default).
        allow_restricted_eval: permits ``ood_ext`` (restricted sources).
        require_val_selection: enforce ``best_split == "val_iid"``.

    Raises:
        ResumeError: checkpoint / ``derived.json`` missing, ``best_split`` not ``val_iid``, manifest changed.
        LicenseTrackError: the run's license track forbids evaluation.
    """

    def __init__(self, run_dir: Path, checkpoint: str = "best", device: torch.device | str = "cpu", *, tiles_root: Path | None = None,
                 num_workers: int | None = None, batch_size: int | None = None, procs_per_node: int = 1,
                 allow_restricted_eval: bool = False, require_val_selection: bool = True) -> None:
        from dmgcd.train import TrainConfig

        if checkpoint not in ("best", "last"):
            raise ValueError(f"checkpoint must be 'best' or 'last', got {checkpoint!r}")
        self.run_dir = Path(run_dir)
        self.tag = checkpoint
        self.device = torch.device(device)
        self.procs_per_node = int(procs_per_node)
        self.allow_restricted_eval = bool(allow_restricted_eval)
        self.ckpt_path = self.run_dir / f"{checkpoint}.pt"
        ck = load_checkpoint(self.ckpt_path, map_location="cpu")
        if require_val_selection and ck.get("best_split") != "val_iid":
            raise ResumeError(
                f"{self.ckpt_path}: best_split is {ck.get('best_split')!r}, expected 'val_iid' — wynik OOD bez uczciwego wyboru checkpointu jest nieważny",
                context={"checkpoint": str(self.ckpt_path), "best_split": ck.get("best_split")},
            )
        self.step = int(ck["step"])
        self.config_hash = ck.get("config_hash")
        names = {f.name for f in dataclasses.fields(TrainConfig)}
        data = {k: v for k, v in dict(ck["config"]).items() if k in names}
        if tiles_root is not None:
            data["tiles_root"] = str(tiles_root)
        self.cfg = dataclass_from_dict(TrainConfig, data)
        validate_track(self.cfg.track, list(self.cfg.sources), allow_restricted_eval=self.allow_restricted_eval, purpose="eval")
        self.manifest = self.cfg.manifest_path()
        derived_path = self.run_dir / "derived.json"
        if not derived_path.is_file():
            raise ResumeError(f"{derived_path} missing: cannot rebuild the model of {self.run_dir}", context={"run_dir": str(self.run_dir)})
        derived = json.loads(derived_path.read_text(encoding="utf-8"))
        trained_on = derived.get("manifest_sha256")
        if trained_on is not None:
            current = sha256_file(self.manifest)
            if trained_on != current:
                raise ResumeError(
                    f"{self.run_dir} was trained on manifest sha256 {trained_on}, {self.manifest} has {current}: splits may differ",
                    context={"trained_on": trained_on, "current": current, "manifest": str(self.manifest)},
                )
        model_cfg = dataclasses.replace(self.cfg, pretrained=False)  # weights come from the checkpoint, never downloaded
        self.model = build_model(model_cfg, bldg_prior=float(derived["bldg_prior"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        del ck
        self.amp = load_precision_lock(require=True) if self.device.type == "cuda" else None
        aug_cfg = load_aug_config(self.cfg.path(self.cfg.aug))
        if num_workers is not None:
            aug_cfg.loader.num_workers = int(num_workers)
        if batch_size is not None:
            aug_cfg.loader.eval_batch_size = int(batch_size)
        self.aug_cfg = aug_cfg
        stats = json.loads(self.cfg.stats_path().read_text(encoding="utf-8"))
        self.gpu_aug = GpuPairAugment(aug_cfg, stats, use_imagenet_norm=bool(self.cfg.pretrained), seed=0, device=self.device)

    @property
    def name(self) -> str:
        """Run directory name."""
        return self.run_dir.name

    def checkpoint_sha256(self) -> str:
        """sha256 of the checkpoint file (freshness key of derived outputs)."""
        return sha256_file(self.ckpt_path)

    # ----------------------------------------------------------------------------- data
    def dataset(self, split: str, manifest: Path | None = None) -> BrightTileDataset:
        """Evaluation dataset of one split (``meta`` included, no CPU geometry)."""
        if split == "ood_ext" and not self.allow_restricted_eval:
            raise LicenseTrackError("ood_ext (restricted sources) requires --allow-restricted-eval", context={"split": split})
        return BrightTileDataset(self.cfg.tiles_dir(), Path(manifest) if manifest is not None else self.manifest, [split],
                                 cpu_geom_aug=False, return_meta=True, allow_ood=split == "ood_test",
                                 allow_restricted=split == "ood_ext", seed=0, tile_size=self.aug_cfg.loader.tile_size)

    def loader(self, split: str, tile_ids: Sequence[str] | None = None, manifest: Path | None = None) -> DataLoader:
        """Deterministic loader over a split, optionally restricted to ``tile_ids`` (kept in tile_id order).

        Raises:
            ValueError: some ``tile_ids`` are not in the split.
        """
        ds: Any = self.dataset(split, manifest)
        if tile_ids is not None:
            index = {t: i for i, t in enumerate(ds.frame["tile_id"].astype(str))}
            missing = [t for t in tile_ids if t not in index]
            if missing:
                raise ValueError(f"{len(missing)} tile id(s) not in split {split}, e.g. {missing[:5]}")
            ds = Subset(ds, sorted(index[t] for t in tile_ids))
        nw = resolve_num_workers(self.aug_cfg.loader.num_workers, self.procs_per_node)
        return DataLoader(ds, batch_size=self.aug_cfg.loader.eval_batch_size, shuffle=False, drop_last=False,
                          **_loader_kwargs(nw, 0, 0, self.aug_cfg.loader.prefetch_factor))

    def to_unit(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Loader batch -> ``pre``/``post`` float32 in [0, 1] and int64 ``mask`` on the device (``meta`` kept)."""
        b = to_device(raw, self.device)
        return {"pre": b["pre"].to(torch.float32) / 255.0, "post": b["post"].to(torch.float32) / 255.0, "mask": b["mask"].long(),
                "meta": raw.get("meta")}

    def normalize(self, pre01: Tensor, post01: Tensor) -> tuple[Tensor, Tensor]:
        """Normalisation of training (``GpuPairAugment`` statistics), channels_last."""
        return self.gpu_aug._normalize(pre01, post01)

    # ----------------------------------------------------------------------------- forward
    def logits(self, pre_n: Tensor, post_n: Tensor) -> tuple[Tensor, Tensor]:
        """``(loc (B, H, W), dmg (B, 3, H, W))`` FP32 logits of one forward pass."""
        if self.amp is not None:
            with torch.autocast(device_type="cuda", dtype=self.amp):
                out = self.model(pre_n, post_n)
        else:
            out = self.model(pre_n, post_n)
        return out["loc"].float()[:, 0], out["dmg"].float()

    def probs(self, pre_n: Tensor, post_n: Tensor, *, tta: bool = False, temperature: Temperature = Temperature()) -> tuple[Tensor, Tensor]:
        """FP32 probabilities ``(q (B, H, W), s (B, 3, H, W))``; with ``tta`` the mean over :data:`TTA_TRANSFORMS`."""
        names: Iterable[str] = TTA_TRANSFORMS if tta else ("identity",)
        q_sum: Tensor | None = None
        s_sum: Tensor | None = None
        n = 0
        for t in names:
            loc, dmg = self.logits(apply_tta(pre_n, t), apply_tta(post_n, t))
            q, s = probs_from_logits(apply_tta(loc, t), apply_tta(dmg, t), temperature)
            q_sum = q if q_sum is None else q_sum + q
            s_sum = s if s_sum is None else s_sum + s
            n += 1
        assert q_sum is not None and s_sum is not None
        return q_sum / n, s_sum / n


def tile_bounds_from_row(row: Any, size: int) -> tuple[float, float, float, float]:
    """``(minx, miny, maxx, maxy)`` in the tile's own CRS from the manifest affine ``transform_a..f``."""
    a, b, c, d, e, f = (float(row[f"transform_{k}"]) for k in "abcdef")
    xs = np.array([0.0, size, 0.0, size])
    ys = np.array([0.0, 0.0, size, size])
    gx = a * xs + b * ys + c
    gy = d * xs + e * ys + f
    return float(gx.min()), float(gy.min()), float(gx.max()), float(gy.max())

