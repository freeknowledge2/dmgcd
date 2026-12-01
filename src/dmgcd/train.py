"""Stage 3 training: strict FP16 on CUDA, bit-exact resume on CPU-debug, time budget, SIGTERM, provenance.

``python -m dmgcd.train --config configs/train_A.yaml --run-dir <dir> --seed 0 --device cuda:0 [--resume auto]``

Everything that is not orchestration lives in a dedicated module and is only wired here: the model
(``dmgcd.models.registry.build_model``), the loss (``dmgcd.losses.DamageLoss``), the data
(``dmgcd.data.loaders.build_*_loader`` + ``GpuPairAugment`` before every forward), the metrics
(``dmgcd.metrics.DamageMetrics``) and checkpoints (``dmgcd.checkpoint``).

Exit codes (``@cli_entry``): 0 completed / time_budget_reached / interrupted, 2 environment, 3 data,
4 license, 5 disk, 6 config/resume, 7 diverged, 8 overfit gate failed, 1 unexpected.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import yaml
from torch import nn

from dmgcd.checkpoint import (
    capture_rng_state,
    code_version,
    config_hash,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from dmgcd.config import dataclass_from_dict, load_config_dict, save_resolved_config
from dmgcd.data.augmentations import CpuGeomCfg, GpuPairAugment, load_aug_config
from dmgcd.data.loaders import LoaderSpec, build_eval_loader, build_train_loader, to_device
from dmgcd.data.prewarm import prewarm_tiles
from dmgcd.data.tables import read_parquet
from dmgcd.disk import require_free_gb
from dmgcd.errors import (
    CliResult,
    ConfigMismatchError,
    DataIntegrityError,
    EnvironmentPreconditionError,
    LicenseTrackError,
    QualityGateError,
    ResumeError,
    TrainingDivergedError,
    cli_entry,
)
from dmgcd.io_utils import atomic_write_json, atomic_write_text, sha256_file
from dmgcd.licenses import load_registry, validate_track, write_provenance
from dmgcd.logging_utils import setup_logging
from dmgcd.losses import DamageLoss, compute_class_weights
from dmgcd.metrics import DamageMetrics
from dmgcd.models.registry import INPUT_MODES, build_model
from dmgcd.platform_utils import is_windows, project_root, register_shutdown_handlers, shutdown_requested
from dmgcd.precision import load_precision_lock, lock_path, read_lock
from dmgcd.seed import seed_everything

__all__ = ["SplitsCfg", "TrainConfig", "OVERRIDE_KEYS", "DERIVED_KEYS", "FORBIDDEN_SPLITS", "load_train_config", "run_config_hash", "main"]

log = logging.getLogger(__name__)

OVERRIDE_KEYS = frozenset({"batch_size", "ddp", "max_iters"})
DERIVED_KEYS = ("bldg_prior", "class_weights")
FORBIDDEN_SPLITS = frozenset({"ood_test", "ood_ext", "discard"})
SMOKE = {"max_iters": 200, "eval_every": 100, "train_items": 64, "val_items": 32}
OVERFIT = {"max_iters": 300, "tiles": 8, "lr_mult": 3.0, "f1_loc": 0.9, "f1_dmg": 0.7}
_DEFAULT_SAVE_ESTIMATE_S = 120.0


# ------------------------------------------------------------------------------------------ config
@dataclass
class SplitsCfg:
    """Training and validation splits (never ood_test / ood_ext / discard)."""

    train: list[str] = field(default_factory=lambda: ["train"])
    val: list[str] = field(default_factory=lambda: ["val_iid"])


@dataclass
class TrainConfig:
    """Schema of ``configs/train_*.yaml`` (``base:`` inheritance via :mod:`dmgcd.config`)."""

    sources: list[str]
    tiles_root: str
    model: str = "siamese_unet"
    encoder: str = "resnet34"
    pretrained: bool = True
    shared_encoder: bool = False
    fusion: str = "concat"
    in_chans_pre: int = 3
    in_chans_post: int = 1
    dec_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32, 16])
    batch_size: int = 8
    max_iters: int = 25000
    eval_every: int = 1000
    eval_every_wall_min: float | None = None
    log_every: int = 50
    checkpoint_every_min: float = 15.0
    clip_grad: float = 1.0
    w_loc: float = 1.0
    w_dmg: float = 1.0
    lr_encoder: float = 1e-4
    lr_rest: float = 3e-4
    weight_decay: float = 1e-4
    warmup_iters: int = 500
    min_lr: float = 1e-6
    max_bad_steps: int = 50
    track: str = "research"
    allow_restricted_training: bool = False
    ddp: bool = False
    splits: SplitsCfg = field(default_factory=SplitsCfg)
    manifest: str | None = None
    stats: str | None = None
    splits_file: str | None = None
    aug: str = "configs/aug.yaml"
    # Model B only (Stage 4): ChangeMamba output mapping / constructor kwargs; absent from train_A.yaml,
    # so the merged dict (and the config_hash) of Baseline A runs is unchanged
    output_map: dict[str, dict[str, Any]] | None = None
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    # Research gate G1 (RESEARCH_PROTOCOL.md): "optical_only" feeds a constant post tensor (zeros after the SAR
    # normalisation = the training-set mean SAR value) to the unchanged architecture in training AND evaluation
    # (forward pre-hook installed by models.registry.build_model). Absent from train_A.yaml / train_B_*.yaml, so
    # their merged dicts and config_hash values are unchanged.
    input_mode: str = "optical_sar"

    def __post_init__(self) -> None:
        problems = []
        for name in ("batch_size", "max_iters", "eval_every", "log_every", "max_bad_steps"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} must be > 0, got {getattr(self, name)}")
        if self.warmup_iters < 0:
            problems.append(f"warmup_iters must be >= 0, got {self.warmup_iters}")
        for name in ("lr_encoder", "lr_rest", "min_lr", "clip_grad", "checkpoint_every_min"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} must be > 0, got {getattr(self, name)}")
        if self.min_lr > min(self.lr_encoder, self.lr_rest):
            problems.append(f"min_lr {self.min_lr} exceeds a base learning rate")
        if len(self.dec_channels) != 5:
            problems.append(f"dec_channels needs 5 values, got {self.dec_channels}")
        if self.input_mode not in INPUT_MODES:
            problems.append(f"input_mode must be one of {list(INPUT_MODES)}, got {self.input_mode!r}")
        if problems:
            raise ConfigMismatchError("invalid training config: " + "; ".join(problems), context={"problems": problems})

    # resolved paths (relative entries are relative to the repository root)
    def path(self, value: str | None) -> Path | None:
        """``value`` as an absolute path (``None`` stays ``None``)."""
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else project_root() / p

    def tiles_dir(self) -> Path:
        """Tiles directory."""
        p = self.path(self.tiles_root)
        assert p is not None
        return p

    def manifest_path(self) -> Path:
        """``manifest`` or ``<tiles_root>/manifest_tiles.parquet``."""
        return self.path(self.manifest) or self.tiles_dir() / "manifest_tiles.parquet"

    def stats_path(self) -> Path:
        """``stats`` or ``<tiles_root>/stats.json``."""
        return self.path(self.stats) or self.tiles_dir() / "stats.json"

    def splits_path(self) -> Path:
        """``splits_file`` or ``<tiles_root>/meta/splits_bright.yaml``."""
        return self.path(self.splits_file) or self.tiles_dir() / "meta" / "splits_bright.yaml"


def _find_derived_keys(d: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(d, dict):
        for k, v in d.items():
            where = f"{prefix}.{k}" if prefix else str(k)
            if k in DERIVED_KEYS:
                hits.append(where)
            hits += _find_derived_keys(v, where)
    return hits


def _apply_overrides(merged: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ConfigMismatchError(f"--override expects key=value, got {item!r}", context={"override": item})
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in OVERRIDE_KEYS:
            raise ConfigMismatchError(
                f"--override key {key!r} not allowed (allowed: {sorted(OVERRIDE_KEYS)})", context={"key": key, "allowed": sorted(OVERRIDE_KEYS)}
            )
        value = yaml.safe_load(raw)
        merged[key] = value
        applied[key] = value
    return applied


def load_train_config(path: Path, overrides: list[str] | None = None) -> tuple[TrainConfig, dict[str, Any]]:
    """Merged YAML (``base:`` resolved) + whitelisted overrides -> validated :class:`TrainConfig`.

    Returns:
        ``(cfg, merged_dict)``; the dict is what ``config_resolved.yaml`` records.

    Raises:
        ConfigMismatchError: derived quantities in YAML, override outside the whitelist, schema errors.
    """
    merged = load_config_dict(Path(path))
    hits = _find_derived_keys(merged)
    if hits:
        raise ConfigMismatchError(
            f"{hits} in {path}: wielkość pochodna z danych, nie konfiguracja (a data-derived quantity, computed by train.py into derived.json)",
            context={"keys": hits, "config": str(path)},
        )
    _apply_overrides(merged, list(overrides or []))
    cfg = dataclass_from_dict(TrainConfig, merged)
    return cfg, merged


# ------------------------------------------------------------------------------------------ helpers
@dataclass
class _Dist:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    enabled: bool = False

    @property
    def main(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.enabled:
            torch.distributed.barrier()


def _init_distributed(device_arg: str) -> tuple[_Dist, torch.device]:
    if "LOCAL_RANK" not in os.environ:
        return _Dist(), torch.device(device_arg)
    if is_windows():
        raise EnvironmentPreconditionError("DDP (LOCAL_RANK set) is not supported on Windows (NCCL unavailable)")
    if not torch.cuda.is_available():
        raise EnvironmentPreconditionError("DDP requested (LOCAL_RANK set) but CUDA is not available")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl")
    d = _Dist(rank=torch.distributed.get_rank(), world_size=torch.distributed.get_world_size(), local_rank=local_rank, enabled=True)
    return d, torch.device(f"cuda:{local_rank}")


def _weights_entry_for(cfg: TrainConfig) -> str:
    return "changemamba_vmamba_weights" if cfg.model.startswith("changemamba") else "timm_imagenet_weights"


def _check_pretrained_sources(cfg: TrainConfig) -> None:
    """``pretrained: true`` requires the matching weights entry among the (expanded) sources (exit 4)."""
    if not cfg.pretrained:
        return
    reg = load_registry()
    expanded, _ = reg.expand(cfg.sources)
    want = _weights_entry_for(cfg)
    entries = {e.id: e for e in reg.with_ancestors(expanded)} if expanded else {}
    entry = entries.get(want)
    if entry is None or entry.kind != "weights":
        raise LicenseTrackError(
            f"pretrained: true for encoder {cfg.encoder!r} needs the weights source {want!r} in sources {cfg.sources}",
            context={"encoder": cfg.encoder, "missing": want, "sources": cfg.sources},
        )
    if want == "timm_imagenet_weights" and entry.timm_models and cfg.encoder not in entry.timm_models:
        raise LicenseTrackError(
            f"encoder {cfg.encoder!r} is not listed in {want}.timm_models {list(entry.timm_models)}",
            context={"encoder": cfg.encoder, "missing": f"{want}:{cfg.encoder}", "timm_models": list(entry.timm_models)},
        )


def _compute_derived(cfg: TrainConfig, run_dir: Path) -> dict[str, Any]:
    manifest = cfg.manifest_path()
    df = read_parquet(manifest)
    train = df[df["split"].isin(cfg.splits.train)]
    if train.empty:
        raise DataIntegrityError(f"{manifest}: no tiles in train splits {cfg.splits.train}", context={"manifest": str(manifest)})
    px = {c: float(train[c].to_numpy(dtype=np.float64).sum()) for c in ("px_0", "px_1", "px_2", "px_3")}
    denom = px["px_0"] + px["px_1"] + px["px_2"] + px["px_3"]
    prior = (px["px_1"] + px["px_2"] + px["px_3"]) / denom if denom > 0 else math.nan
    if not 0.001 < prior < 0.999:
        raise DataIntegrityError(
            f"bldg_prior {prior} from {manifest} (splits {cfg.splits.train}) outside (0.001, 0.999)", context={"bldg_prior": prior, "pixels": px}
        )
    weights = compute_class_weights(manifest, cfg.splits.train[0] if len(cfg.splits.train) == 1 else "train", run_dir / "class_weights.json")
    return {
        "bldg_prior": prior,
        "class_weights": weights,
        "manifest_sha256": sha256_file(manifest),
        "train_splits": list(cfg.splits.train),
        "computed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _derived(cfg: TrainConfig, run_dir: Path, dist: _Dist) -> dict[str, Any]:
    """Read ``derived.json`` (resume) or compute it once (rank 0) and write atomically."""
    path = run_dir / "derived.json"
    if not path.is_file() and dist.main:
        atomic_write_json(path, _compute_derived(cfg, run_dir))
        log.info("derived.json written: %s", path)
    dist.barrier()
    data = json.loads(path.read_text(encoding="utf-8"))
    current = sha256_file(cfg.manifest_path())
    if data.get("manifest_sha256") != current:
        raise ResumeError(
            f"derived.json was computed for manifest sha256 {data.get('manifest_sha256')}, current manifest is {current}",
            context={"derived": data.get("manifest_sha256"), "current": current},
        )
    return data


def _lr_lambda(base_lr: float, cfg: TrainConfig, max_iters: int, warmup_iters: int):  # noqa: ANN202 - closure for LambdaLR
    warm = int(warmup_iters)
    floor = cfg.min_lr / base_lr

    def f(step: int) -> float:
        if warm > 0 and step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, max_iters - warm))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))

    return f


def _optimizer(model: nn.Module, cfg: TrainConfig, lr_mult: float, max_iters: int, warmup_iters: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {(e, d): [] for e in (True, False) for d in (True, False)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = name.startswith(("enc_pre.", "enc_post."))
        decay = p.ndim > 1  # biases and norm affine parameters: no weight decay
        groups[(is_enc, decay)].append(p)
    param_groups, lambdas = [], []
    for (is_enc, decay), params in groups.items():
        if not params:
            continue
        lr = (cfg.lr_encoder if is_enc else cfg.lr_rest) * lr_mult
        param_groups.append({"params": params, "lr": lr, "weight_decay": cfg.weight_decay if decay else 0.0,
                             "name": f"{'encoder' if is_enc else 'rest'}_{'decay' if decay else 'no_decay'}"})
        lambdas.append(_lr_lambda(lr, cfg, max_iters, warmup_iters))
    opt = torch.optim.AdamW(param_groups)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambdas)


def _require_augmented(batch: dict[str, Any]) -> None:
    """The model only accepts float32 batches produced by GpuPairAugment (AGENTS.md tensor contract)."""
    for k in ("pre", "post"):
        if batch[k].dtype != torch.float32:
            raise TypeError(
                f"batch nie przeszedł przez GpuPairAugment: {k} is {batch[k].dtype}, expected torch.float32 "
                "(loader batches are uint8; call gpu_aug(to_device(batch, device), train=...) before the model)"
            )


def _overfit_manifest(cfg: TrainConfig, run_dir: Path, seed: int) -> Path:
    df = read_parquet(cfg.manifest_path())
    cand = df[df["split"].isin(cfg.splits.train) & ((df["px_2"] + df["px_3"]) > 0)]
    if len(cand) < OVERFIT["tiles"]:
        raise DataIntegrityError(
            f"--overfit needs {OVERFIT['tiles']} train tiles with damaged/destroyed pixels, found {len(cand)}", context={"found": len(cand)}
        )
    pick = np.sort(np.random.default_rng(seed).choice(len(cand), size=OVERFIT["tiles"], replace=False))
    path = run_dir / "overfit_manifest.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    cand.iloc[pick].reset_index(drop=True).to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=True) + "\n")
        fh.flush()


def _truncate_jsonl(path: Path, max_step: int) -> None:
    """Drop log records written after the checkpoint we resume from (they will be re-done)."""
    if not path.is_file():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            log.warning("metrics.jsonl: dropping unparsable line %r", line[:80])
            continue
        if int(rec.get("step", 0)) <= max_step:
            keep.append(line)
    atomic_write_text(path, "".join(f"{x}\n" for x in keep))


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


# ------------------------------------------------------------------------------------------ trainer
class _Trainer:
    """Holds the wired components and the loop state (rank-aware)."""

    def __init__(self, args: argparse.Namespace, cfg: TrainConfig, resolved: dict[str, Any], run_dir: Path, dist: _Dist, device: torch.device) -> None:
        self.args, self.cfg, self.resolved, self.run_dir, self.dist, self.device = args, cfg, resolved, run_dir, dist, device
        self.mode = "overfit" if args.overfit else ("smoke" if args.smoke else "full")
        self.cuda = device.type == "cuda"
        self.amp_dtype = load_precision_lock(require=True) if self.cuda else None
        self.max_iters = int(resolved["max_iters"])
        self.eval_every = int(resolved["eval_every"])
        self.lr_mult = OVERFIT["lr_mult"] if args.overfit else 1.0
        self.t_start = time.monotonic()
        self.budget_s = float(args.time_budget_h) * 3600.0
        self.metrics_path = run_dir / "metrics.jsonl"
        self.step = 0
        self.best_metric = -math.inf
        self.best_step = -1
        self.best_split = ",".join(cfg.splits.val) if not args.overfit else "overfit_train_tiles"
        self.skipped_total = 0
        self.non_finite_total = 0
        self.consecutive_bad = 0
        self.eval_save_times: list[float] = []
        self.last_eval_step = -1
        self.last_eval_wall = time.monotonic()
        self.last_ckpt_wall = time.monotonic()
        self.data_s_total = 0.0
        self.compute_s_total = 0.0
        self.trained_iters = 0
        self.last_metrics: dict[str, Any] | None = None

    # ---- construction
    def build(self, derived: dict[str, Any], config_hash_value: str, provenance: dict[str, Any]) -> None:
        cfg, args = self.cfg, self.args
        self.config_hash = config_hash_value
        self.provenance = provenance
        self.model: nn.Module = build_model(cfg, bldg_prior=float(derived["bldg_prior"])).to(self.device)
        if self.dist.enabled:
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[self.dist.local_rank], gradient_as_bucket_view=True)
        self.criterion = DamageLoss(dmg_class_weights=torch.tensor(derived["class_weights"]), w_loc=cfg.w_loc, w_dmg=cfg.w_dmg).to(self.device)
        self.optimizer, self.scheduler = _optimizer(self.model, cfg, self.lr_mult, self.max_iters, int(self.resolved["warmup_iters"]))
        self.scaler = torch.amp.GradScaler("cuda") if self.cuda else None

        aug_cfg = load_aug_config(cfg.path(cfg.aug))  # type: ignore[arg-type]
        aug_cfg.loader.batch_size = cfg.batch_size
        if args.num_workers is not None:
            aug_cfg.loader.num_workers = int(args.num_workers)
        if args.overfit:
            # "no augmentation" must include the CPU flips/rot90 of the train loader, otherwise the model sees
            # 8 tiles x 8 orientations while the gate evaluates the original orientation
            aug_cfg.cpu_geom = CpuGeomCfg(p_hflip=0.0, p_vflip=0.0, rot90=False)
        self.aug_cfg = aug_cfg
        stats = json.loads(cfg.stats_path().read_text(encoding="utf-8"))
        manifest = cfg.manifest_path()
        train_splits, val_splits = list(cfg.splits.train), list(cfg.splits.val)
        train_items = val_items = None
        if args.overfit:
            manifest = _overfit_manifest(cfg, self.run_dir, args.seed) if self.dist.main else self.run_dir / "overfit_manifest.parquet"
            self.dist.barrier()
            val_splits = train_splits
        elif args.smoke:
            train_items, val_items = SMOKE["train_items"], SMOKE["val_items"]
        tiles = cfg.tiles_dir()
        pp = int(args.procs_per_node)
        self.train_spec = LoaderSpec(tiles_root=tiles, manifest=manifest, train_splits=train_splits, eval_splits=val_splits, max_items=train_items)
        self.eval_spec = LoaderSpec(tiles_root=tiles, manifest=manifest, train_splits=train_splits, eval_splits=val_splits, max_items=val_items)
        self.train_loader = build_train_loader(aug_cfg, self.train_spec, self.dist.rank, self.dist.world_size, pp, args.seed)
        self.eval_loader = build_eval_loader(aug_cfg, self.eval_spec, self.dist.rank, self.dist.world_size, pp, args.seed)
        self.gpu_aug = GpuPairAugment(aug_cfg, stats, use_imagenet_norm=cfg.pretrained, seed=args.seed + 7919 * self.dist.rank, device=self.device)
        self.metrics = DamageMetrics(tau=0.5, device=self.device)
        self.train_aug = not args.overfit  # overfit: no augmentation, normalisation stays (train=False)
        log.info(
            "mode=%s device=%s world_size=%d train tiles=%d val tiles=%d batch=%d workers=%s max_iters=%d",
            self.mode, self.device, self.dist.world_size, len(self.train_loader.dataset), len(self.eval_loader.dataset),
            cfg.batch_size, aug_cfg.loader.num_workers, self.max_iters,
        )

    # ---- checkpoint state
    def _state(self) -> dict[str, Any]:
        sampler_state = self.train_loader.sampler.state_dict()
        sampler_state["n_emitted"] = self.step * self.cfg.batch_size  # consumed, not prefetched, indices
        lock = read_lock() if lock_path().is_file() else None
        return {
            "model": _unwrap(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "step": self.step,
            "best_metric": self.best_metric,
            "best_step": self.best_step,
            "best_split": self.best_split,
            "rng": capture_rng_state(),
            "sampler_state": sampler_state,
            "aug_state": self.gpu_aug.state_dict(),
            "config": self.resolved,
            "config_hash": self.config_hash,
            "code_version": code_version(),
            "precision_lock": lock,
            "provenance": self.provenance,
            "counters": {"skipped_total": self.skipped_total, "non_finite_total": self.non_finite_total, "last_eval_step": self.last_eval_step},
        }

    def save(self, name: str) -> float:
        """Rank 0 writes ``name`` atomically; all ranks meet at a barrier. Returns seconds spent."""
        t0 = time.monotonic()
        if self.dist.main:
            save_checkpoint(self.run_dir / name, self._state())
        self.dist.barrier()
        dt = time.monotonic() - t0
        log.info("saved %s at step %d (%.1f s)", name, self.step, dt)
        return dt

    def resume(self, path: Path, allow_change: bool) -> None:
        ck = load_checkpoint(path, map_location="cpu")
        if ck["config_hash"] != self.config_hash:
            diff = {k: {"checkpoint": ck["config"].get(k), "now": self.resolved.get(k)}
                    for k in sorted(set(ck["config"]) | set(self.resolved)) if ck["config"].get(k) != self.resolved.get(k)}
            if not allow_change:
                raise ConfigMismatchError(
                    f"config hash of {path} differs from the current run (changed: {sorted(diff)}); pass --allow-config-change to accept",
                    context={"checkpoint_hash": ck["config_hash"], "current_hash": self.config_hash, "changed": sorted(diff)},
                )
            log.warning("config changed since %s (allowed by --allow-config-change): %s", path, sorted(diff))
            if self.dist.main:
                atomic_write_json(self.run_dir / "config_diff.json", {"from_checkpoint": str(path), "changed": diff})
        _unwrap(self.model).load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck["scaler"] is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.step = int(ck["step"])
        saved = dict(ck["sampler_state"])
        if int(saved["world_size"]) != self.dist.world_size or int(saved["seed"]) != self.train_loader.sampler.seed:
            raise ResumeError(
                f"sampler state of {path} (seed {saved['seed']}, world_size {saved['world_size']}) does not match this run "
                f"(seed {self.train_loader.sampler.seed}, world_size {self.dist.world_size})", context={"sampler_state": saved},
            )
        self.train_loader.sampler.load_state_dict({**saved, "rank": self.dist.rank, "n_emitted": self.step * self.cfg.batch_size})
        self.gpu_aug.load_state_dict(ck["aug_state"])
        restore_rng_state(ck["rng"])
        self.best_metric = float(ck["best_metric"])
        self.best_step = int(ck["best_step"])
        counters = ck.get("counters", {})
        self.skipped_total = int(counters.get("skipped_total", 0))
        self.non_finite_total = int(counters.get("non_finite_total", 0))
        self.last_eval_step = int(counters.get("last_eval_step", -1))
        if self.dist.main:
            _truncate_jsonl(self.metrics_path, self.step)
        log.info("resumed from %s at step %d (best %.4f at %d)", path, self.step, self.best_metric, self.best_step)

    # ---- run state
    def write_state(self, status: str, extra: dict[str, Any] | None = None) -> None:
        if not self.dist.main:
            return
        atomic_write_json(self.run_dir / "run_state.json", {
            "status": status, "step": self.step, "max_iters": self.max_iters, "mode": self.mode,
            "best_metric": None if self.best_step < 0 else self.best_metric, "best_step": self.best_step, "best_split": self.best_split,
            "updated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), **(extra or {}),
        })

    # ---- one optimisation step (AGENTS.md order)
    def train_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        _require_augmented(batch)
        if self.cuda:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                out = self.model(batch["pre"], batch["post"])
        else:
            out = self.model(batch["pre"], batch["post"])
        loss, parts = self.criterion({k: v.float() for k, v in out.items()}, batch["mask"])
        res: dict[str, Any] = {"parts": parts, "grad_norm": math.nan, "skipped": False, "non_finite": False, "out_dtype": str(out["loc"].dtype)}
        if not bool(torch.isfinite(loss)):
            res["non_finite"] = True
            log.warning("step %d: non-finite loss %s, step skipped without backward", self.step, parts["loss"])
            return res
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.clip_grad)
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            skipped = self.scaler.get_scale() < scale_before
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.clip_grad)
            skipped = not bool(torch.isfinite(grad_norm))
            if not skipped:
                self.optimizer.step()
        if not skipped:
            self.scheduler.step()
        res["grad_norm"] = float(grad_norm)
        res["skipped"] = bool(skipped)
        return res

    # ---- evaluation (never ood_test)
    def evaluate(self) -> dict[str, Any]:
        t0 = time.monotonic()
        self.model.eval()
        self.metrics.reset()
        with torch.inference_mode():
            for batch in self.eval_loader:
                batch = self.gpu_aug(to_device(batch, self.device), train=False)
                _require_augmented(batch)
                if self.cuda:
                    with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                        out = self.model(batch["pre"], batch["post"])
                else:
                    out = self.model(batch["pre"], batch["post"])
                self.metrics.update(out, batch["mask"])
        self.metrics.all_reduce()
        res = self.metrics.compute()
        self.model.train()
        res["eval_s"] = time.monotonic() - t0
        self.last_eval_step = self.step
        self.last_eval_wall = time.monotonic()
        self.last_metrics = res
        if self.dist.main:
            _append_jsonl(self.metrics_path, {"type": "eval", "step": self.step, "split": self.best_split, **res})
        log.info("eval step %d: score %.4f F1_loc %.4f F1_dmg %.4f mIoU_4 %.4f (%.1f s)",
                 self.step, res["score"], res["F1_loc"], res["F1_dmg"], res["mIoU_4"], res["eval_s"])
        return res

    def eval_and_save(self) -> dict[str, Any]:
        t0 = time.monotonic()
        res = self.evaluate()
        if res["score"] > self.best_metric:
            self.best_metric, self.best_step = float(res["score"]), self.step
            self.save("best.pt")
        self.save("last.pt")
        self.last_ckpt_wall = time.monotonic()
        self.eval_save_times.append(time.monotonic() - t0)
        return res

    def _budget_exceeded(self, iter_s: float) -> bool:
        reserve = (sum(self.eval_save_times) / len(self.eval_save_times)) if self.eval_save_times else _DEFAULT_SAVE_ESTIMATE_S
        return (time.monotonic() - self.t_start) + 1.25 * reserve + iter_s > self.budget_s

    def _stop_reason(self, iter_s: float, done_here: int) -> str | None:
        reason = None
        if shutdown_requested():
            reason = "interrupted"
        elif self.args.stop_after is not None and done_here >= self.args.stop_after:
            reason = "interrupted"
        elif self._budget_exceeded(iter_s):
            reason = "time_budget_reached"
        if self.dist.enabled:  # every rank must take the same decision
            code = {None: 0, "interrupted": 1, "time_budget_reached": 2}[reason]
            t = torch.tensor([code], device=self.device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
            reason = {0: None, 1: "interrupted", 2: "time_budget_reached"}[int(t.item())]
        return reason

    # ---- main loop
    def loop(self) -> str:
        cfg = self.cfg
        it: Iterator[dict[str, Any]] = iter(self.train_loader)
        done_here = 0
        t_log = time.monotonic()
        win = {"data": 0.0, "compute": 0.0, "iters": 0}
        iter_s = 0.0
        self.model.train()
        while self.step < self.max_iters:
            reason = self._stop_reason(iter_s, done_here)
            if reason is not None:
                log.warning("stopping at step %d: %s", self.step, reason)
                self.save("last.pt")
                self.write_state(reason)
                return reason
            t0 = time.monotonic()
            raw = next(it)
            t1 = time.monotonic()
            batch = self.gpu_aug(to_device(raw, self.device), train=self.train_aug)
            res = self.train_step(batch)
            if self.cuda:
                torch.cuda.synchronize(self.device)
            t2 = time.monotonic()
            self.step += 1
            done_here += 1
            self.trained_iters += 1
            win["data"] += t1 - t0
            win["compute"] += t2 - t1
            win["iters"] += 1
            self.data_s_total += t1 - t0
            self.compute_s_total += t2 - t1
            iter_s = t2 - t0
            bad = res["skipped"] or res["non_finite"]
            self.skipped_total += int(res["skipped"])
            self.non_finite_total += int(res["non_finite"])
            self.consecutive_bad = self.consecutive_bad + 1 if bad else 0
            if self.consecutive_bad > cfg.max_bad_steps:
                self.save("last.pt")
                self.write_state("diverged")
                raise TrainingDivergedError(
                    f"{self.consecutive_bad} consecutive skipped/non-finite steps at step {self.step} (limit {cfg.max_bad_steps})",
                    context={"step": self.step, "skipped_total": self.skipped_total, "non_finite_total": self.non_finite_total},
                )
            if self.step % cfg.log_every == 0 or self.step == self.max_iters:
                self._log_train(res, win, time.monotonic() - t_log)
                t_log = time.monotonic()
                win = {"data": 0.0, "compute": 0.0, "iters": 0}
            wall_due = cfg.eval_every_wall_min is not None and (time.monotonic() - self.last_eval_wall) >= 60.0 * cfg.eval_every_wall_min
            if self.step % self.eval_every == 0 or wall_due:
                self.eval_and_save()
            elif (time.monotonic() - self.last_ckpt_wall) >= 60.0 * cfg.checkpoint_every_min:
                self.save("last.pt")
                self.last_ckpt_wall = time.monotonic()
            if self.step % 50 == 0:
                self.write_state("running")
        if self.last_eval_step != self.step:
            self.eval_and_save()  # also writes last.pt
        self.write_state("completed")
        return "completed"

    def _log_train(self, res: dict[str, Any], win: dict[str, float], wall: float) -> None:
        if not self.dist.main:
            return
        n = max(1, int(win["iters"]))
        it_s = n / wall if wall > 0 else math.nan
        remaining = self.max_iters - self.step
        rec = {
            "type": "train", "step": self.step, "lr": [g["lr"] for g in self.optimizer.param_groups], **res["parts"],
            "grad_norm": res["grad_norm"], "scale": self.scaler.get_scale() if self.scaler is not None else None,
            "skipped_total": self.skipped_total, "non_finite_total": self.non_finite_total,
            "it_s": it_s, "img_s": it_s * self.cfg.batch_size * self.dist.world_size,
            "data_wait_frac": win["data"] / max(1e-9, win["data"] + win["compute"]),
            "max_mem_GB": torch.cuda.max_memory_allocated(self.device) / 1024**3 if self.cuda else 0.0,
            "eta_h": remaining / it_s / 3600.0 if it_s and it_s > 0 else None,
        }
        _append_jsonl(self.metrics_path, rec)
        log.info("step %d loss %.4f it/s %.2f img/s %.1f data_wait %.0f%% scale %s",
                 self.step, rec["loss"], it_s, rec["img_s"], 100 * rec["data_wait_frac"], rec["scale"])

    def final_report(self, status: str, wall_s: float) -> dict[str, Any]:
        steps = max(1, self.trained_iters)
        rep = {
            "status": status, "mode": self.mode, "step": self.step, "max_iters": self.max_iters,
            "best_metric": None if self.best_step < 0 else self.best_metric, "best_step": self.best_step, "best_split": self.best_split,
            "last_eval": self.last_metrics, "wall_s": wall_s,
            "img_s": steps * self.cfg.batch_size * self.dist.world_size / max(1e-9, self.data_s_total + self.compute_s_total),
            "data_wait_frac": self.data_s_total / max(1e-9, self.data_s_total + self.compute_s_total),
            "skipped_ratio": self.skipped_total / max(1, self.step), "non_finite_total": self.non_finite_total,
            "config_hash": self.config_hash,
        }
        if self.dist.main:
            atomic_write_json(self.run_dir / "final_report.json", rep)
        return rep


# ------------------------------------------------------------------------------------------ CLI
def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.train", description="Stage 3 training (strict FP16, resumable)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", required=True, help="cuda:N or cpu (cpu requires --cpu-debug)")
    p.add_argument("--resume", default=None, help="auto | <path to last.pt>")
    p.add_argument("--resume-from-input", type=Path, default=None, help="copy last.pt/best.pt/metrics.jsonl/run_state.json from here, then auto")
    p.add_argument("--allow-config-change", action="store_true")
    p.add_argument("--time-budget-h", type=float, default=11.25)
    p.add_argument("--max-iters", type=int, default=None, help="same as --override max_iters=N")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help=f"{SMOKE['train_items']} train / {SMOKE['val_items']} val tiles, {SMOKE['max_iters']} it, eval every {SMOKE['eval_every']}")
    mode.add_argument("--overfit", action="store_true", help=f"{OVERFIT['tiles']} damaged tiles, no augmentation, {OVERFIT['max_iters']} it, lr x{OVERFIT['lr_mult']}")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--procs-per-node", type=int, default=1)
    p.add_argument("--cpu-debug", action="store_true", help="allow --device cpu (FP32, deterministic; tests only)")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help=f"only {sorted(OVERRIDE_KEYS)}")
    p.add_argument("--stop-after", type=int, default=None, help="end this process after N iterations like a session kill (status interrupted)")
    p.add_argument("--prewarm-threads", type=int, default=0, help="read all train/val tile files once before training (Kaggle cold cache); 0 = off")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _preflight(cfg: TrainConfig, args: argparse.Namespace, run_dir: Path) -> None:
    validate_track(cfg.track, list(cfg.sources), allow_restricted_training=cfg.allow_restricted_training, purpose="train")
    _check_pretrained_sources(cfg)
    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise EnvironmentPreconditionError(f"--device {args.device} but CUDA is not available", context={"device": args.device})
    elif str(args.device) == "cpu":
        if not args.cpu_debug:
            raise EnvironmentPreconditionError("--device cpu is only for tests: pass --cpu-debug", context={"device": args.device})
    else:
        raise EnvironmentPreconditionError(f"--device must be cuda:N or cpu, got {args.device!r}", context={"device": args.device})
    if str(args.device).startswith("cuda"):
        load_precision_lock(require=True)
    bad = sorted(FORBIDDEN_SPLITS & (set(cfg.splits.train) | set(cfg.splits.val)))
    if bad:
        raise ConfigMismatchError(f"splits {bad} must never be used for training or checkpoint selection", context={"splits": dataclasses.asdict(cfg.splits)})
    require_free_gb(run_dir, 2)


def _resolved(merged: dict[str, Any], args: argparse.Namespace, run_dir: Path, cfg: TrainConfig) -> dict[str, Any]:
    r = dict(merged)
    r["warmup_iters"] = int(cfg.warmup_iters)
    if args.smoke:
        r["max_iters"], r["eval_every"] = SMOKE["max_iters"], SMOKE["eval_every"]
    if args.overfit:
        r["max_iters"] = OVERFIT["max_iters"]
    for item in args.override:  # an explicit override beats the mode defaults
        key, _, raw = item.partition("=")
        if key.strip() == "max_iters":
            r["max_iters"] = int(yaml.safe_load(raw))
    if args.max_iters is not None:
        r["max_iters"] = int(args.max_iters)
    if args.overfit:
        r["eval_every"] = int(r["max_iters"])
    if args.overfit or args.smoke:
        # short runs: the full-run warm-up (500 it) would keep the LR below its peak for the whole run
        r["warmup_iters"] = min(int(r["warmup_iters"]), int(r["max_iters"]) // 10)
    r.update({
        "seed": int(args.seed), "mode": "overfit" if args.overfit else ("smoke" if args.smoke else "full"),
        "run_dir": str(run_dir), "device": str(args.device), "num_workers": args.num_workers,
        "procs_per_node": int(args.procs_per_node), "time_budget_h": float(args.time_budget_h),
    })
    return r


def run_config_hash(config: Path, seed: int, overrides: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """``config_hash`` that ``python -m dmgcd.train --config <config> --seed <seed> [--override ...]`` (full mode)
    records in ``final_report.json`` / its checkpoints, computed without training.

    Uses the very same path as :func:`main` (argument defaults, :func:`load_train_config`,
    :func:`_resolved`, :func:`dmgcd.checkpoint.config_hash` with the precision lock), so ``run_matrix``
    recognises finished runs — e.g. the Baseline A runs of Kaggle version #6 — by hash equality.

    Returns:
        ``(hash, resolved_config)``.

    Raises:
        ConfigMismatchError: invalid config or override; FileNotFoundError: manifest / splits file missing.
    """
    overrides = list(overrides or [])
    argv = ["--config", str(config), "--run-dir", "run_matrix", "--seed", str(int(seed)), "--device", "cuda:0"]
    for item in overrides:
        argv += ["--override", item]
    args = _parse_args(argv)
    cfg, merged = load_train_config(Path(config), overrides)
    resolved = _resolved(merged, args, Path(args.run_dir), cfg)
    amp = read_lock()["amp_dtype"] if lock_path().is_file() else None
    return config_hash(resolved, cfg.manifest_path(), cfg.splits_path(), amp), resolved


def _prepare_resume(args: argparse.Namespace, run_dir: Path) -> Path | None:
    if args.resume_from_input is not None:
        src = Path(args.resume_from_input)
        if (run_dir / "last.pt").exists():
            raise ResumeError(f"--resume-from-input needs an empty run dir, {run_dir} already has last.pt", context={"run_dir": str(run_dir)})
        copied = []
        for name in ("last.pt", "best.pt", "metrics.jsonl", "run_state.json", "derived.json", "class_weights.json", "config_resolved.yaml"):
            if (src / name).is_file():
                shutil.copy2(src / name, run_dir / name)
                copied.append(name)
        if "last.pt" not in copied:
            raise ResumeError(f"--resume-from-input {src} has no last.pt", context={"input": str(src)})
        log.info("copied %s from %s", copied, src)
        args.resume = "auto"
    if args.resume is None:
        if (run_dir / "last.pt").exists():
            raise ResumeError(f"{run_dir} already holds last.pt: pass --resume auto to continue or use a new --run-dir", context={"run_dir": str(run_dir)})
        return None
    if args.resume == "auto":
        return run_dir / "last.pt" if (run_dir / "last.pt").is_file() else None
    path = Path(args.resume)
    if not path.is_file():
        raise ResumeError(f"--resume {path}: file not found", context={"path": str(path)})
    return path


@cli_entry("run-dir", command="train")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring for exit codes."""
    t_proc = time.monotonic()
    args = _parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, args.log_level)
    cfg, merged = load_train_config(args.config, [*args.override, *([f"max_iters={args.max_iters}"] if args.max_iters is not None else [])])
    _preflight(cfg, args, run_dir)
    dist, device = _init_distributed(args.device)
    try:
        return _run(cfg, merged, args, run_dir, dist, device, t_proc)
    finally:
        if dist.enabled:
            torch.distributed.destroy_process_group()


def _run(cfg: TrainConfig, merged: dict[str, Any], args: argparse.Namespace, run_dir: Path, dist: _Dist, device: torch.device, t_proc: float) -> CliResult:
    if cfg.ddp and not dist.enabled:
        log.warning("ddp: true but LOCAL_RANK is not set: running a single process (use torchrun / GpuSlotRunner use_torchrun)")
    resume_path = _prepare_resume(args, run_dir)
    state_file = run_dir / "run_state.json"
    if resume_path is not None and state_file.is_file():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        if prev.get("status") == "completed":
            log.info("run in %s already completed at step %s: nothing to do", run_dir, prev.get("step"))
            return CliResult(status="completed", details={"already_completed": True, "run_state": prev},
                             summary=[f"train: {run_dir} already completed (step {prev.get('step')})"])
    resolved = _resolved(merged, args, run_dir, cfg)
    for p, what in ((cfg.manifest_path(), "manifest"), (cfg.splits_path(), "splits file"), (cfg.stats_path(), "stats.json")):
        if not p.is_file():
            raise DataIntegrityError(f"{what} not found: {p}", context={"path": str(p)})
    amp = read_lock()["amp_dtype"] if lock_path().is_file() else None
    chash = config_hash(resolved, cfg.manifest_path(), cfg.splits_path(), amp)
    derived = _derived(cfg, run_dir, dist)
    if dist.main:
        if resume_path is None:
            save_resolved_config(resolved, run_dir)
        write_provenance(run_dir, list(cfg.sources), track=cfg.track)
    dist.barrier()
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))

    seed_everything(args.seed, deterministic=device.type == "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if args.prewarm_threads > 0:
        prewarm_tiles(cfg.tiles_dir(), sorted(set(cfg.splits.train) | set(cfg.splits.val)), threads=args.prewarm_threads, manifest=cfg.manifest_path())

    trainer = _Trainer(args, cfg, resolved, run_dir, dist, device)
    trainer.build(derived, chash, provenance)
    if resume_path is not None:
        trainer.resume(resume_path, args.allow_config_change)
    register_shutdown_handlers(lambda: log.warning("shutdown requested: last.pt will be written at the next iteration"))
    trainer.write_state("running")
    try:
        status = trainer.loop()
    except (TrainingDivergedError, KeyboardInterrupt):
        raise
    except Exception:
        trainer.write_state("failed")
        raise
    rep = trainer.final_report(status, time.monotonic() - t_proc)
    if dist.main:
        write_provenance(run_dir, list(cfg.sources), track=cfg.track)
    summary = [
        f"train: {status} at step {trainer.step}/{trainer.max_iters} ({trainer.mode}) in {rep['wall_s'] / 60:.1f} min",
        f"  best score {rep['best_metric']} at step {rep['best_step']} on {rep['best_split']}; img/s {rep['img_s']:.1f}, data wait {100 * rep['data_wait_frac']:.0f}%",
        f"  -> {run_dir}",
    ]
    if args.overfit and status == "completed":
        last = trainer.last_metrics or {}
        f1_loc, f1_dmg = float(last.get("F1_loc", math.nan)), float(last.get("F1_dmg", math.nan))
        gate = {"F1_loc": f1_loc, "F1_dmg": f1_dmg, "need_F1_loc": OVERFIT["f1_loc"], "need_F1_dmg": OVERFIT["f1_dmg"]}
        if not (f1_loc > OVERFIT["f1_loc"] and f1_dmg > OVERFIT["f1_dmg"]):
            raise QualityGateError(f"overfit gate failed: F1_loc {f1_loc:.4f} (need > {OVERFIT['f1_loc']}), F1_dmg {f1_dmg:.4f} (need > {OVERFIT['f1_dmg']})", context=gate)
        summary.append(f"  overfit gate PASS: F1_loc {f1_loc:.4f}, F1_dmg {f1_dmg:.4f}")
        rep["overfit_gate"] = {**gate, "pass": True}
    return CliResult(status=status, details=rep, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
