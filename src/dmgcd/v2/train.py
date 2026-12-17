"""Unified DMGCD 2.0 trainer for campaign I: B-REDUCED (official UNet), M1 (dual ResNet-34) and M2 (DamageFormer).

All three models share this loop, data, sampler, augmentation, optimizer (AdamW, constant lr), precision (FP16
autocast + GradScaler on CUDA), checkpointing, access control, dataset lock and evaluation; only the model, its
pretrained encoder file and (for DamageFormer) the upstream auxiliary building loss differ (``dmgcd.v2.models``).
Section below: the B-REDUCED recipe and the Kaggle hardening, which apply to every model.

Recipe (``bda_benchmark/script/standard_ML/train_UNet.py`` @59269142): UNet from scratch, input ``cat(RGB, SAR x3)``
with ImageNet normalisation on the 0..255 scale, loss ``CE + 0.75 * Lovasz-softmax(softmax(logits), ignore=255)``,
AdamW lr 1e-4 constant, weight decay 5e-3, batch 16, crop 640, flips + rot90. Deliberate differences (each recorded
in ``run_manifest.json``): FP16 autocast + GradScaler on CUDA (upstream FP32), CE with ``ignore_index=255`` (upstream
has none; 255 appears only in padding), optional DDP over 2 GPUs with a global batch of 16 split across ranks and
SyncBatchNorm, gradient clipping (``clip_grad_norm``, default 0 = off as upstream), a step budget far below the
official 50 000 steps, per-sample deterministic augmentation streams, and evaluation on last.pt (protocol 2.0) with
best-on-val kept as metadata and an optional ``best_val.pt`` (selected on the event-macro mIoU; upstream selects on
pixel-pooled mIoU over the whole val set, so best_val.pt only approximates the official selection rule).

Kaggle hardening: ``last.pt`` every ``ckpt_every_min`` (<= 15) minutes, at every evaluation, on SIGINT/SIGTERM/
SIGBREAK and when ``--time-budget-h`` is reached; ``--resume auto`` continues from ``last.pt`` with the same samples,
augmentations and RNG states (bitwise identical to an uninterrupted run on CPU, see tests/test_train_v2.py).
The stop decision is agreed across ranks every step (all-reduce of a flag), so all ranks checkpoint together.

``python -m dmgcd.v2.train --config configs/v2/campaign1/X01_b_reduced.yaml --run-dir RUN --device cuda``
(DDP: ``torchrun --standalone --nproc_per_node 2 -m dmgcd.v2.train ...``).
"""

from __future__ import annotations

import time

_PROCESS_T0 = time.monotonic()  # before the heavy imports: session time includes import, DDP init and data setup

import argparse
import contextlib
import logging
import math
import signal
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as tdist
import yaml
from torch import nn
from torch.utils.data import DataLoader

from dmgcd.access_lock import authorize, check_events, load_policy
from dmgcd.checkpoint import capture_rng_state, code_version, restore_rng_state
from dmgcd.config import config_hash as dict_hash
from dmgcd.disk import require_free_gb
from dmgcd.errors import CliResult, ConfigMismatchError, DataIntegrityError, ResumeError, TrainingDivergedError, cli_entry
from dmgcd.io_utils import atomic_torch_save, atomic_write_json, sha256_file
from dmgcd.licenses import validate_track, write_provenance
from dmgcd.platform_utils import project_root, register_shutdown_handlers, shutdown_requested
from dmgcd.precision import load_precision_lock
from dmgcd.seed import seed_everything, seed_worker
from dmgcd.v2.budget import BudgetLogger
from dmgcd.v2.data import BrightRawDataset, ResumableShardSampler, event_of, read_id_list
from dmgcd.v2.dist import DistInfo, destroy, init_from_env
from dmgcd.v2.dataset_lock import verify_run_inputs
from dmgcd.v2.evaluate import evaluate, summarise
from dmgcd.v2.models import build_model, count_parameters, loss_for
from dmgcd.v2.seeds import derive_seed

__all__ = ["DEFAULTS", "load_config", "loss_fn", "Trainer", "main"]

log = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "experiment_id": "B-REDUCED", "track": "research", "sources": ["bright:@rcore", "bright_benchmark_code"],
    "allow_restricted_training": False, "data_root": None, "train_list": None, "val_list": None,
    "include_events": None, "crop": 640, "global_batch": 16, "lr": 1e-4, "weight_decay": 5e-3, "lovasz_weight": 0.75,
    "clip_grad_norm": 0.0, "max_steps": 12000, "eval_every_steps": 1000, "ckpt_every_min": 15.0, "seed": 0,
    "sync_bn": True, "keep_best_val": True, "val_split_name": "val_iid", "phase": "campaign1", "min_components": 50,
    "max_consecutive_bad_steps": 20, "access_policy": None, "access_log": None, "deterministic": False,
    "model": "bright_unet", "encoder_weights": None, "encoder_weights_sha256": None, "grad_checkpoint": False,
    "micro_batch": None, "lr_schedule": "constant", "dataset_lock": None, "verify_files": 64, "log_every_steps": 200,
    "dataset_lock_sha256": None, "access_policy_sha256": None, "val_max_tiles": None,
}
SCHEDULES = ("constant",)
RUNTIME_KEYS = frozenset({"data_root", "access_log", "access_policy", "train_list", "val_list", "dataset_lock", "encoder_weights",
                          "verify_files", "log_every_steps"})  # locations / logging; list and weight contents are hashed
# With a constant learning rate the optimisation regime does not depend on the planned length, so max_steps can be
# extended on resume without changing the regime (recorded in "extensions"); any other schedule makes it semantic.
SCHEDULE_NEUTRAL_IF_CONSTANT = frozenset({"max_steps"})
MIN_GRAD_SCALE = 2.0 ** -8
V2_REQUIRED = ("model", "optimizer", "scaler", "step", "sampler", "rng", "config", "config_hash", "history",
               "run_wall_s", "code_version")


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """DEFAULTS <- YAML <- overrides; unknown keys raise.

    Raises:
        ConfigMismatchError: unknown key, ``ckpt_every_min > 15`` or ``global_batch`` not positive.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = dict(DEFAULTS)
    for src in (raw, overrides or {}):
        unknown = sorted(set(src) - set(DEFAULTS))
        if unknown:
            raise ConfigMismatchError(f"unknown config keys {unknown} in {path}", context={"path": str(path), "unknown": unknown})
        cfg.update(src)
    if float(cfg["ckpt_every_min"]) > 15.0:
        raise ConfigMismatchError(f"ckpt_every_min={cfg['ckpt_every_min']} > 15 violates the project contract", context={})
    if cfg["eval_every_steps"] is None:
        raise ConfigMismatchError(f"eval_every_steps is not set in {path} (set by plan_steps_v2.py after X00)", context={"path": str(path)})
    if cfg["max_steps"] is None:
        raise ConfigMismatchError(f"max_steps is not set in {path}: campaign configs get it from tools/research_v2/plan_steps_v2.py "
                                  "after X00 (or --set max_steps=N for a smoke run)", context={"path": str(path)})
    if int(cfg["global_batch"]) < 1:
        raise ConfigMismatchError(f"global_batch must be >= 1, got {cfg['global_batch']}", context={})
    if cfg["lr_schedule"] not in SCHEDULES:
        raise ConfigMismatchError(f"lr_schedule {cfg['lr_schedule']!r} not supported; supported {SCHEDULES}", context={})
    for key in ("train_list", "val_list", "dataset_lock"):
        if cfg[key] and not Path(cfg[key]).is_absolute() and not Path(cfg[key]).is_file():
            cfg[key] = str(project_root() / cfg[key])  # repo-relative split lists work from any working directory
    return cfg


def loss_fn(logits: torch.Tensor, target: torch.Tensor, lovasz_weight: float) -> torch.Tensor:
    """Damage loss in FP32: ``CE(ignore 255) + lovasz_weight * Lovasz-softmax(softmax(logits))`` (all models)."""
    return loss_for("bright_unet", {"dmg": logits}, target, lovasz_weight)


def _check_weights_registry(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Pretrained encoders must come from an approved entry of ``configs/v2/weights_registry_v2.yaml``.

    Raises:
        ConfigMismatchError: weights given without sha256, unknown model/entry pairing, or prefix mismatch.
    """
    if not cfg["encoder_weights"]:
        if cfg["encoder_weights_sha256"]:
            raise ConfigMismatchError(
                f"encoder_weights_sha256 is pinned but encoder_weights (the file path) is not set: model {cfg['model']!r} would "
                "silently train from random weights; pass --set encoder_weights=<path of the pinned file>",
                context={"model": cfg["model"], "encoder_weights_sha256": cfg["encoder_weights_sha256"]})
        return None
    if not cfg["encoder_weights_sha256"]:
        raise ConfigMismatchError("encoder_weights requires encoder_weights_sha256 (pin the exact file)", context={})
    reg = yaml.safe_load((project_root() / "configs" / "v2" / "weights_registry_v2.yaml").read_text(encoding="utf-8"))
    for name, e in reg["weights"].items():
        if cfg["model"] in e["used_by"] and e["research_ok"]:
            pre = e.get("sha256_prefix")
            if pre and not str(cfg["encoder_weights_sha256"]).startswith(pre):
                raise ConfigMismatchError(f"encoder_weights_sha256 does not start with the registered prefix {pre} of {name}", context={})
            rid = e.get("registry_id")
            if rid and rid not in cfg["sources"]:
                raise ConfigMismatchError(f"encoder weights {name} come from registry source {rid!r}; add it to sources (provenance)",
                                          context={"sources": cfg["sources"]})
            return {"entry": name, **e}
    raise ConfigMismatchError(f"no approved weights entry for model {cfg['model']!r} in weights_registry_v2.yaml", context={})


def _check_pinned_file(cfg: dict[str, Any], key: str) -> str | None:
    """If ``<key>_sha256`` is pinned (frozen campaign configs), the file given in ``key`` must have exactly that sha256.

    Raises:
        DataIntegrityError: pinned but the file is missing or its content differs (stale or edited lock / policy).
    """
    pinned = cfg[f"{key}_sha256"]
    if not pinned:
        return None
    path = Path(cfg[key]) if cfg[key] else None
    if path is None or not path.is_file():
        raise DataIntegrityError(f"{key}_sha256 is pinned but {key} file {path} is missing", context={"key": key, "path": str(path)})
    got = sha256_file(path)
    if got != pinned:
        raise DataIntegrityError(f"{key} {path} has sha256 {got}, the frozen config pins {pinned}: stale or modified file refused",
                                 context={"key": key, "path": str(path), "sha256": got, "expected": pinned})
    return got


def deviations_from_upstream(cfg: dict[str, Any], ddp: bool, micro: int, per_rank_batch: int) -> list[str]:
    """Differences from the model's upstream recipe, recorded in run_manifest.json (per model)."""
    common = ["fp16_autocast_on_cuda", "ddp_sync_bn" if ddp else "single_process", "reduced_steps_vs_upstream",
              "deterministic_per_sample_augmentation", "primary_checkpoint_last", "constant_lr_adamw_1e-4_wd_5e-3",
              "crop_640_flips_rot90_official_rejection_crop"]
    if micro != per_rank_batch:
        common.append(f"gradient_accumulation_{per_rank_batch // micro}x{micro}")
    model = cfg["model"]
    if model == "bright_unet":
        return [*common, "ce_ignore_index_255 (upstream UNet CE has no ignore_index)"]
    if model == "dual_r34_unet":
        return [*common, "no upstream: DMGCD 2.0 baseline M1 (dual ResNet-34 timm a1_in1k, |diff| fusion, UNet decoder)",
                "loss = B-REDUCED loss (CE ignore 255 + 0.75 Lovasz)"]
    return [*common, "ce_ignore_index_255 for dmg and loc CE (upstream ce_loss_clf has no ignore_index)",
            "upstream 'skip batch if all labels are 255' dropped: an all-255 micro-batch gives a non-finite CE and the whole "
            "optimizer step is skipped by the agreed finite check (counted in skipped_steps)",
            "swin_t weights loaded from a sha256-pinned local IMAGENET1K_V1 file (upstream swin_t(weights=Swin_T_Weights) "
                     "raises TypeError)", "unused swin norm/head frozen", "global batch 16 (upstream DamageFormer script: 8)",
            "grad_checkpoint" if cfg.get("grad_checkpoint") else "no_grad_checkpoint"]


def _filter_ids(ids: list[str], include: list[str] | None) -> list[str]:
    if include is None:
        return ids
    keep = set(include)
    return [i for i in ids if event_of(i) in keep]


def _check_event_sources(cfg: dict[str, Any], ids: list[str]) -> None:
    """Licence-track check on the events actually present in the training ids, not only on the declared sources.

    Every training event must be declared (``bright:<event>`` or a group containing it; the umbrella id ``bright``
    does not count) and must pass :func:`validate_track` itself, so restricted events (R-ext) need
    ``allow_restricted_training`` even when the config declares a permissive umbrella source.

    Raises:
        DataIntegrityError: an event in the ids is not declared in ``sources`` (exit 3).
        LicenseTrackError: an event is unknown to the registry or not allowed on the track (exit 4).
    """
    from dmgcd.licenses import load_registry

    expanded, _ = load_registry().expand(list(cfg["sources"]))
    events = sorted({event_of(i) for i in ids})
    undeclared = [e for e in events if f"bright:{e}" not in set(expanded)]
    if undeclared:
        raise DataIntegrityError(f"training ids contain events {undeclared} not declared in sources {cfg['sources']}",
                                 context={"undeclared": undeclared})
    validate_track(cfg["track"], [f"bright:{e}" for e in events],
                   allow_restricted_training=bool(cfg["allow_restricted_training"]))


class Trainer:
    """Wired model, optimizer, data and loop state of one rank."""

    def __init__(self, cfg: dict[str, Any], run_dir: Path, info: DistInfo, device: torch.device, *, num_workers: int,
                 time_budget_h: float, debug_signal_at_step: int | None = None,
                 debug_nonfinite_at_attempt: int | None = None) -> None:
        self.cfg, self.run_dir, self.info, self.device = cfg, run_dir, info, device
        self.cuda = device.type == "cuda"
        self.num_workers = num_workers
        self.budget_s = float(time_budget_h) * 3600.0
        self.debug_signal_at_step = debug_signal_at_step
        # test hook: make the loss non-finite on the LAST rank only, at optimizer attempt N (DDP agreement test)
        self.debug_nonfinite_at_attempt = debug_nonfinite_at_attempt
        if self.cuda:
            load_precision_lock(require=True)
        world = info.world_size
        if int(cfg["global_batch"]) % world:
            raise ConfigMismatchError(f"global_batch {cfg['global_batch']} not divisible by world_size {world}", context={})
        self.batch = int(cfg["global_batch"]) // world
        self.micro = int(cfg["micro_batch"] or self.batch)
        if self.batch % self.micro:
            raise ConfigMismatchError(f"per-rank batch {self.batch} not divisible by micro_batch {self.micro}", context={})
        self.accum = self.batch // self.micro
        if cfg["dataset_lock"] is None:
            raise DataIntegrityError("dataset_lock is required: training on an unapproved dataset/fold manifest is refused", context={})
        self.lock_record = verify_run_inputs(Path(cfg["dataset_lock"]), data_root=Path(cfg["data_root"]), train_list=Path(cfg["train_list"]),
                                             val_list=Path(cfg["val_list"]) if cfg["val_list"] else None,
                                             verify_files=int(cfg["verify_files"]) if info.main else 0)
        self.weights_entry = _check_weights_registry(cfg)
        self.pinned_inputs = {"dataset_lock_sha256": _check_pinned_file(cfg, "dataset_lock"),
                              "access_policy_sha256": _check_pinned_file(cfg, "access_policy")}
        self.config_change_allowed: list[str] = []
        seed_everything(derive_seed(int(cfg["seed"]), "global"), deterministic=bool(cfg["deterministic"]))
        root = Path(cfg["data_root"])
        self.train_ids = _filter_ids(read_id_list(Path(cfg["train_list"])), cfg["include_events"])
        self.val_ids = _filter_ids(read_id_list(Path(cfg["val_list"])), cfg["include_events"]) if cfg["val_list"] else []
        if cfg["val_max_tiles"]:  # smoke / benchmark runs only (hashed): the first N ids of the locked list, sorted
            self.val_ids = sorted(self.val_ids)[: int(cfg["val_max_tiles"])]
        overlap = set(self.train_ids) & set(self.val_ids)
        if overlap:
            raise DataIntegrityError(f"{len(overlap)} ids in both train and val lists", context={"examples": sorted(overlap)[:5]})
        _check_event_sources(cfg, self.train_ids)
        if cfg["access_policy"]:
            policy = load_policy(Path(cfg["access_policy"]))
            check_events(policy, {event_of(i) for i in self.train_ids}, split="train")
            check_events(policy, {event_of(i) for i in self.val_ids}, split=str(cfg["val_split_name"]))
        self.train_ds = BrightRawDataset(root, self.train_ids, train=True, crop=int(cfg["crop"]), seed=int(cfg["seed"]))
        self.val_ds = BrightRawDataset(root, self.val_ids, train=False) if self.val_ids else None
        self.sampler = ResumableShardSampler(len(self.train_ids), batch_size=self.batch, seed=int(cfg["seed"]),
                                             rank=info.rank, world_size=world)
        torch.manual_seed(derive_seed(int(cfg["seed"]), "init"))
        model: nn.Module = build_model(cfg)
        self.n_params = count_parameters(model)
        if info.enabled and self.cuda and cfg["sync_bn"]:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        self.model = model.to(device).to(memory_format=torch.channels_last)
        if info.enabled:
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[info.local_rank] if self.cuda else None)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        self.step = 0
        self.history: list[dict[str, Any]] = []
        self.best_val = -math.inf
        self.best_val_step = -1
        self.bad_streak = 0
        self.skipped = 0  # optimizer attempts skipped because a loss was non-finite (data consumed, no update, step not counted)
        # Counters kept apart (AUD-07): ``step`` counts attempts with a finite loss (it drives max_steps, evaluation and the
        # sampler) and INCLUDES AMP-overflow attempts, where GradScaler skipped the weight update.
        self.attempts = 0
        self.optimizer_updates = 0
        self.amp_overflow_skips = 0
        self.last_eval_step = -1
        self.last_eval_summary: dict[str, Any] | None = None
        self.prior_wall_s = 0.0
        self.window = self._empty_window()
        self.extensions: list[dict[str, Any]] = []
        neutral = SCHEDULE_NEUTRAL_IF_CONSTANT if cfg["lr_schedule"] == "constant" else frozenset()
        sem = {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS and k not in neutral}
        self.config_hash = dict_hash({**sem, "train_lists_sha256": sha256_file(Path(cfg["train_list"])),
                                      "val_list_sha256": sha256_file(Path(cfg["val_list"])) if cfg["val_list"] else None,
                                      "world_size": world, "encoder_weights_sha256": cfg["encoder_weights_sha256"]})
        self.budget: BudgetLogger | None = None
        self.t_session_start = _PROCESS_T0

    @property
    def core(self) -> nn.Module:
        """Model without the DDP wrapper."""
        return self.model.module if isinstance(self.model, nn.parallel.DistributedDataParallel) else self.model

    # ---------------------------------------------------------------- checkpoints
    def state(self) -> dict[str, Any]:
        """Full resumable state (rank 0's view; ``rng_per_rank`` holds every rank's RNG states, gathered in :meth:`save`)."""
        return {"model": self.core.state_dict(), "optimizer": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                "step": self.step, "sampler": self.sampler.state_dict(), "rng": capture_rng_state(),
                "rng_per_rank": getattr(self, "_rng_per_rank", None), "config": self.cfg,
                "config_hash": self.config_hash, "history": self.history, "best_val": self.best_val,
                "best_val_step": self.best_val_step, "skipped": self.skipped, "counters": self.counters(),
                "run_wall_s": self.budget.total_wall_s() if self.budget else self.prior_wall_s,
                "code_version": code_version(), "experiment_id": self.cfg["experiment_id"], "extensions": self.extensions}

    def save(self, name: str, reason: str) -> None:
        """Rank 0 writes ``name`` atomically (free space checked); all ranks meet at a barrier.

        Every rank's RNG states are gathered first (all ranks call ``save``), so a resumed DDP run restores each rank's own
        generators instead of copying rank 0's to all ranks.
        """
        if self.info.enabled:
            gathered: list[Any] = [None] * self.info.world_size
            tdist.all_gather_object(gathered, capture_rng_state())
            self._rng_per_rank = gathered
        else:
            self._rng_per_rank = [capture_rng_state()]
        if self.info.main:
            require_free_gb(self.run_dir, 0.5)
            t0 = time.monotonic()
            atomic_torch_save(self.state(), self.run_dir / name)
            save_s = round(time.monotonic() - t0, 3)
            if self.budget:
                self.budget.record("checkpoint", step=self.step, samples=self.step * int(self.cfg["global_batch"]),
                                   name=name, reason=reason, save_s=save_s,
                                   bytes=(self.run_dir / name).stat().st_size, **(self.pop_stats() if reason == "periodic" else {}))
        self.info.barrier()

    def resume(self, path: Path, allow_change: bool = False) -> None:
        """Restore everything written by :meth:`state`.

        Raises:
            ResumeError: missing keys or a sampler layout (seed, world size, batch, n_items) that differs.
            ConfigMismatchError: config hash differs and ``allow_change`` is false.
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        missing = [k for k in V2_REQUIRED if k not in ck]
        if missing:
            raise ResumeError(f"checkpoint {path} lacks keys {missing}", context={"path": str(path)})
        if ck["config_hash"] != self.config_hash:
            changed = sorted(k for k in set(ck["config"]) | set(self.cfg) if ck["config"].get(k) != self.cfg.get(k))
            if not allow_change:
                raise ConfigMismatchError(f"config of {path} differs (changed keys {changed}); refusing to resume",
                                          context={"changed": changed})
            self.config_change_allowed = changed
        mine = self.sampler.state_dict()
        for k in ("seed", "world_size", "batch_size", "n_items"):
            if int(ck["sampler"][k]) != int(mine[k]):
                raise ResumeError(f"sampler {k} {ck['sampler'][k]} in {path} != {mine[k]} now", context={"key": k})
        self.core.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.scaler.load_state_dict(ck["scaler"])
        self.sampler.load_state_dict(ck["sampler"])
        self.step = int(ck["step"])
        self.history = list(ck["history"])
        self.best_val, self.best_val_step = float(ck["best_val"]), int(ck["best_val_step"])
        self.skipped = int(ck.get("skipped", 0))
        c = ck.get("counters") or {}
        self.attempts = int(c.get("attempted_steps", self.step + self.skipped))
        self.optimizer_updates = int(c.get("optimizer_updates", self.step))
        self.amp_overflow_skips = int(c.get("amp_overflow_skips", 0))
        self.prior_wall_s = float(ck["run_wall_s"])
        self.extensions = list(ck.get("extensions", []))
        if self.config_change_allowed:
            self.extensions.append({"at_step": self.step, "allow_config_change": True, "changed_keys": self.config_change_allowed,
                                    "config_hash_from": ck["config_hash"], "config_hash_to": self.config_hash})
            log.warning("--allow-config-change: resumed with changed keys %s (recorded)", self.config_change_allowed)
        old_max, new_max = int(ck["config"]["max_steps"]), int(self.cfg["max_steps"])
        if new_max != old_max:
            if new_max < self.step:
                raise ConfigMismatchError(f"max_steps {new_max} < steps already done {self.step}", context={})
            self.extensions.append({"at_step": self.step, "max_steps_from": old_max, "max_steps_to": new_max})
            log.warning("max_steps changed %d -> %d at step %d (constant lr: regime unchanged, recorded)", old_max, new_max, self.step)
        for g in self.opt.param_groups:
            if not math.isclose(float(g["lr"]), float(self.cfg["lr"]), rel_tol=0, abs_tol=0):
                raise ResumeError(f"optimizer lr {g['lr']} in {path} != configured constant lr {self.cfg['lr']}", context={})
        per_rank = ck.get("rng_per_rank")
        if per_rank is not None and len(per_rank) == self.info.world_size:
            restore_rng_state(per_rank[self.info.rank])
        else:  # checkpoints written before per-rank gathering, or a different world size (sampler check refuses the latter)
            restore_rng_state(ck["rng"])
        log.info("resumed %s at step %d (epoch %d, position %d)", path, self.step, self.sampler.epoch, self.sampler.position)

    # ---------------------------------------------------------------- loop
    def _loader(self) -> DataLoader:
        self.train_ds.set_epoch(self.sampler.epoch)
        g = torch.Generator().manual_seed(derive_seed(int(self.cfg["seed"]), "loader", self.sampler.epoch, self.info.rank))
        return DataLoader(self.train_ds, batch_size=self.batch, sampler=self.sampler, num_workers=self.num_workers,
                          worker_init_fn=seed_worker if self.num_workers else None, generator=g, drop_last=False,
                          pin_memory=self.cuda, persistent_workers=False)

    def _stop_agreed(self, local: bool) -> bool:
        if not self.info.enabled:
            return local
        flag = torch.tensor([1.0 if local else 0.0], device=self.device)
        tdist.all_reduce(flag, op=tdist.ReduceOp.MAX)
        return bool(flag.item() > 0)

    def _finite_agreed(self, loss: torch.Tensor) -> bool:
        finite = torch.isfinite(loss.detach()).float().reshape(1)
        if self.info.enabled:
            tdist.all_reduce(finite, op=tdist.ReduceOp.MIN)
        return bool(finite.item() >= 1)

    def train_step(self, batch: dict[str, Any]) -> float | None:
        """One optimizer step over the per-rank batch in ``accum`` micro-batches (gradient accumulation; DDP syncs
        only on the last one). Returns the mean loss, or ``None`` when the step was skipped because some micro-batch
        loss was non-finite on any rank (decided with a MIN all-reduce, so all ranks skip together)."""
        self.attempts += 1
        pre = batch["pre"].to(self.device, non_blocking=True)
        post = batch["post"].to(self.device, non_blocking=True)
        target = batch["mask"].to(self.device, non_blocking=True)
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(self.accum):
            sl = slice(i * self.micro, (i + 1) * self.micro)
            last = i == self.accum - 1
            ctx = self.model.no_sync() if (self.info.enabled and not last) else contextlib.nullcontext()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.cuda):
                    out = self.model(pre[sl], post[sl])
                loss = loss_for(str(self.cfg["model"]), out, target[sl], float(self.cfg["lovasz_weight"]))
                if (self.debug_nonfinite_at_attempt == self.attempts and i == 0
                        and self.info.rank == self.info.world_size - 1):
                    loss = loss * float("nan")
                if not self._finite_agreed(loss):
                    self.opt.zero_grad(set_to_none=True)
                    self.bad_streak += 1
                    self.skipped += 1
                    if self.bad_streak > int(self.cfg["max_consecutive_bad_steps"]):
                        raise TrainingDivergedError(f"{self.bad_streak} consecutive non-finite losses at step {self.step}",
                                                    context={"step": self.step})
                    return None
                self.scaler.scale(loss / self.accum).backward()
            total += float(loss.detach()) / self.accum
        self.bad_streak = 0
        self.scaler.unscale_(self.opt)
        if float(self.cfg["clip_grad_norm"]) > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg["clip_grad_norm"]))
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        if self.cuda and self.scaler.get_scale() < scale_before:
            # GradScaler found inf/NaN gradients and skipped optimizer.step(); identical on every rank (gradients are
            # all-reduced before unscale_), so all ranks skip together
            self.amp_overflow_skips += 1
            self.window["scale_drops"] += 1
            if self.scaler.get_scale() < MIN_GRAD_SCALE:
                raise TrainingDivergedError(f"GradScaler scale {self.scaler.get_scale():.3g} < {MIN_GRAD_SCALE} at step {self.step}: "
                                            "persistent FP16 overflow", context={"step": self.step, "scale": self.scaler.get_scale()})
        else:
            self.optimizer_updates += 1
        self.window["loss_sum"] += total
        self.window["n"] += 1
        return total

    def counters(self) -> dict[str, int]:
        """Attempted steps, successful optimizer updates, the two kinds of skips and the data actually consumed."""
        gb = int(self.cfg["global_batch"])
        return {"attempted_steps": self.attempts, "finite_loss_steps": self.step, "optimizer_updates": self.optimizer_updates,
                "skipped_nonfinite_loss": self.skipped, "amp_overflow_skips": self.amp_overflow_skips,
                "samples_consumed": self.attempts * gb, "samples_in_optimizer_updates": self.optimizer_updates * gb}

    @staticmethod
    def _empty_window() -> dict[str, Any]:
        return {"loss_sum": 0.0, "n": 0, "scale_drops": 0, "data_wait_s": 0.0, "step_s": 0.0}

    def pop_stats(self) -> dict[str, Any]:
        """Statistics since the previous call: mean loss, lr, GradScaler scale and drops, data-wait fraction, global
        samples/s over pure step time, and peak allocated / reserved VRAM of this rank (peak counters are reset)."""
        w = self.window
        out: dict[str, Any] = {
            "train_loss_mean": w["loss_sum"] / w["n"] if w["n"] else math.nan, "steps_in_window": w["n"],
            "lr": float(self.opt.param_groups[0]["lr"]),
            "grad_scale": float(self.scaler.get_scale()) if self.cuda else None, "grad_scale_drops": w["scale_drops"],
            "data_wait_frac": w["data_wait_s"] / w["step_s"] if w["step_s"] > 0 else math.nan,
            "samples_per_s_global": w["n"] * int(self.cfg["global_batch"]) / w["step_s"] if w["step_s"] > 0 else math.nan,
            "peak_vram_alloc_gb": torch.cuda.max_memory_allocated(self.device) / 1e9 if self.cuda else None,
            "peak_vram_reserved_gb": torch.cuda.max_memory_reserved(self.device) / 1e9 if self.cuda else None,
            **self.counters(),
        }
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.window = self._empty_window()
        return out

    def run_eval(self) -> dict[str, Any] | None:
        """Evaluate on the validation list (access-checked), update history and best-val metadata."""
        if self.val_ds is None:
            return None
        if self.info.main and self.cfg["access_policy"]:
            authorize(load_policy(Path(self.cfg["access_policy"])), split=str(self.cfg["val_split_name"]),
                      purpose="monitoring", phase=str(self.cfg["phase"]), model_hash=f"{self.config_hash}:step{self.step}",
                      log_path=Path(self.cfg["access_log"] or self.run_dir / "access_log.jsonl"))
        t0 = time.monotonic()
        records = evaluate(self.core, self.val_ds, self.device, self.info, batch_size=max(1, self.batch // 2),
                           num_workers=self.num_workers)
        s = summarise(records, min_components=int(self.cfg["min_components"]))
        self.last_eval_step, self.last_eval_summary = self.step, s
        m = s["macro"]
        rec = {"step": self.step, "split": self.cfg["val_split_name"], "eF1_DD": m["eF1_DD"],
               "mIoU_official_macro": m["macro_mIoU_official"], "n_events_primary": m["n_events_primary"],
               "FAR_DD_noDamageEvents": m["FAR_DD_noDamageEvents"], "eval_s": round(time.monotonic() - t0, 2),
               "n_val_tiles": len(self.val_ds),
               **self.pop_stats()}
        self.history.append(rec)
        improved = not math.isnan(m["macro_mIoU_official"]) and m["macro_mIoU_official"] > self.best_val
        if improved:
            self.best_val, self.best_val_step = float(m["macro_mIoU_official"]), self.step
        if self.info.main:
            atomic_write_json(self.run_dir / "eval" / f"val_step{self.step:07d}.json", s)
            if self.budget:
                self.budget.record("eval", step=self.step, samples=self.step * int(self.cfg["global_batch"]),
                                   **{k: v for k, v in rec.items() if k != "step"})
        if improved and self.cfg["keep_best_val"]:
            self.save("best_val.pt", "best_val_mIoU")
        return rec

    def _agree(self, stop: bool, ckpt_due: bool, out_of_time: bool) -> tuple[bool, bool, bool]:
        """One MAX all-reduce of (stop, ckpt_due, out_of_time): every rank takes the same branch (no collective
        reordering when per-rank clocks disagree on the 15-minute checkpoint or the time budget)."""
        if not self.info.enabled:
            return stop, ckpt_due, out_of_time
        flags = torch.tensor([float(stop), float(ckpt_due), float(out_of_time)], device=self.device)
        tdist.all_reduce(flags, op=tdist.ReduceOp.MAX)
        return bool(flags[0] > 0), bool(flags[1] > 0), bool(flags[2] > 0)

    def fit(self) -> str:
        """Train until ``max_steps``, a shutdown signal or the time budget; returns the final status."""
        cfg = self.cfg
        max_steps, eval_every = int(cfg["max_steps"]), int(cfg["eval_every_steps"])
        ckpt_s = float(cfg["ckpt_every_min"]) * 60.0
        last_ckpt = time.monotonic()
        t_session = self.t_session_start
        status = "completed"
        while self.step < max_steps:
            it = iter(self._loader())
            exhausted = False
            while True:
                t_wait = time.monotonic()
                try:
                    batch = next(it)
                except StopIteration:
                    exhausted = True
                    break
                t_compute = time.monotonic()
                loss = self.train_step(batch)
                self.window["data_wait_s"] += t_compute - t_wait
                self.window["step_s"] += time.monotonic() - t_wait
                self.sampler.position += 1
                if loss is not None:
                    self.step += 1
                if loss is not None and self.step % int(self.cfg["log_every_steps"]) == 0:
                    stats = self.pop_stats()
                    if self.info.main:
                        log.info("step %d loss %.4f samples/s %.2f", self.step, stats["train_loss_mean"], stats["samples_per_s_global"])
                        if self.budget:
                            self.budget.record("train_window", step=self.step, samples=self.step * int(self.cfg["global_batch"]), **stats)
                if self.debug_signal_at_step is not None and self.step == self.debug_signal_at_step and self.info.main:
                    signal.raise_signal(signal.SIGINT)  # goes through the Python handler on Windows and POSIX
                    self.debug_signal_at_step = None
                if eval_every > 0 and loss is not None and self.step % eval_every == 0:
                    self.run_eval()
                    self.save("last.pt", "eval")
                    last_ckpt = time.monotonic()
                out_of_time = time.monotonic() - t_session > self.budget_s
                stop, ckpt_due, out_of_time = self._agree(shutdown_requested() or out_of_time,
                                                          time.monotonic() - last_ckpt > ckpt_s, out_of_time)
                if stop or self.step >= max_steps:
                    if stop:
                        status = "time_budget_reached" if out_of_time else "interrupted_checkpointed"
                    break
                if ckpt_due:
                    self.save("last.pt", "periodic")
                    last_ckpt = time.monotonic()
            if not exhausted:
                break
            self.sampler.epoch += 1
            self.sampler.position = 0
        if status == "completed" and self.val_ds is not None and self.last_eval_step != self.step:
            self.run_eval()  # the final weights are evaluated even when max_steps is not a multiple of eval_every_steps
        self.save("last.pt", status)
        if status == "completed" and self.val_ds is not None and self.info.main:
            self.write_final_eval(status)
        return status

    def write_final_eval(self, status: str) -> None:
        """``final_eval.json``: metrics of exactly the weights in last.pt (evaluated right before the final save, no
        optimizer update in between) with the checkpoint sha256, step, split and the protocol metrics."""
        ck = self.run_dir / "last.pt"
        atomic_write_json(self.run_dir / "final_eval.json", {
            "checkpoint": "last.pt", "checkpoint_sha256": sha256_file(ck), "step": self.step, "evaluated_at_step": self.last_eval_step,
            "split": self.cfg["val_split_name"], "status": status, "max_steps": int(self.cfg["max_steps"]),
            "completed_planned_budget": self.step >= int(self.cfg["max_steps"]), "counters": self.counters(),
            "config_hash": self.config_hash, "summary": self.last_eval_summary})


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m dmgcd.v2.train", description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--resume", default="auto", help="auto | none | path to a checkpoint")
    ap.add_argument("--time-budget-h", type=float, default=11.25)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--access-log", type=Path, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=YAML", help="config override, repeatable")
    ap.add_argument("--allow-config-change", action="store_true")
    ap.add_argument("--debug-signal-at-step", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--debug-nonfinite-at-attempt", type=int, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


@cli_entry("run-dir", command="train_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Validate the licence track, train (or resume) and write the run manifest, provenance and budget log."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    overrides: dict[str, Any] = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    if a.data_root is not None:
        overrides["data_root"] = str(a.data_root)
    if a.access_log is not None:
        overrides["access_log"] = str(a.access_log)
    cfg = load_config(a.config, overrides)
    if cfg["access_policy"] is None:
        cfg["access_policy"] = str(project_root() / "configs" / "v2" / "access_policy.json")
    validate_track(cfg["track"], list(cfg["sources"]), allow_restricted_training=bool(cfg["allow_restricted_training"]))
    info, device = init_from_env(a.device)
    try:
        a.run_dir.mkdir(parents=True, exist_ok=True)
        register_shutdown_handlers(lambda: None)
        tr = Trainer(cfg, a.run_dir, info, device, num_workers=a.num_workers, time_budget_h=a.time_budget_h,
                     debug_signal_at_step=a.debug_signal_at_step, debug_nonfinite_at_attempt=a.debug_nonfinite_at_attempt)
        last = a.run_dir / "last.pt"
        resume_from = None if a.resume == "none" else (last if a.resume == "auto" else Path(a.resume))
        if resume_from is not None and resume_from.is_file():
            tr.resume(resume_from, allow_change=a.allow_config_change)
        elif a.resume not in ("auto", "none"):
            raise ResumeError(f"--resume {a.resume}: file not found", context={"path": a.resume})
        tr.budget = BudgetLogger(a.run_dir / "budget_log.jsonl", run_id=tr.config_hash[:12], world_size=info.world_size,
                                 n_gpus=torch.cuda.device_count() if tr.cuda else 0, enabled=info.main, prior_wall_s=tr.prior_wall_s,
                                 t0=_PROCESS_T0)
        if info.main:
            write_provenance(a.run_dir, list(cfg["sources"]), track=cfg["track"])
            atomic_write_json(a.run_dir / "run_manifest.json", {
                "experiment_id": cfg["experiment_id"], "config": cfg, "config_hash": tr.config_hash,
                "code_version": code_version(), "torch": torch.__version__, "world_size": info.world_size,
                "device": str(device), "precision": "fp16_autocast" if tr.cuda else "fp32_cpu",
                "per_rank_batch": tr.batch, "micro_batch": tr.micro, "accum_steps": tr.accum, "model": cfg["model"],
                "parameters": tr.n_params, "encoder_weights": tr.weights_entry, "dataset_lock": tr.lock_record,
                "extensions": tr.extensions, "lr_schedule": cfg["lr_schedule"],
                "allow_config_change_flag": bool(a.allow_config_change), "config_change_allowed_keys": tr.config_change_allowed,
                "pinned_inputs_verified": tr.pinned_inputs,
                "n_train_tiles": len(tr.train_ids), "n_val_tiles": len(tr.val_ids),
                "events_train": sorted({event_of(i) for i in tr.train_ids}),
                "deviations_from_upstream": deviations_from_upstream(cfg, info.enabled, tr.micro, tr.batch),
                "resumed_from_step": tr.step})
            tr.budget.record("session_start", step=tr.step, samples=tr.step * int(cfg["global_batch"]))
        status = tr.fit()
        if info.main:
            tr.budget.record("session_end", step=tr.step, samples=tr.step * int(cfg["global_batch"]), status=status)
            atomic_write_json(a.run_dir / "train_summary.json", {"status": status, "step": tr.step, "history": tr.history,
                                                                "best_val_mIoU": tr.best_val, "best_val_step": tr.best_val_step,
                                                                "skipped_steps": tr.skipped, "config_hash": tr.config_hash,
                                                                "counters": tr.counters(), "max_steps": int(cfg["max_steps"]),
                                                                "completed_planned_budget": status == "completed" and tr.step >= int(cfg["max_steps"]),
                                                                "final_eval": "final_eval.json" if (a.run_dir / "final_eval.json").is_file() else None})
        return CliResult(status=status, details={"step": tr.step, "config_hash": tr.config_hash},
                         summary=[f"{cfg['experiment_id']}: {status} at step {tr.step}"])
    finally:
        destroy(info)


if __name__ == "__main__":
    raise SystemExit(main())
