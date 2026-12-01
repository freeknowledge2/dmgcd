"""Post-training evaluation of one run on IID and OOD splits (never used for checkpoint selection).

``python -m dmgcd.evaluate_run --run-dir <dir> --splits val_iid,test_iid,ood_test [--checkpoints best,last]
[--allow-restricted-eval]``

For every requested checkpoint (``best`` = ``best.pt``, the checkpoint selected on ``val_iid``; ``last`` =
``last.pt``, the end of training, for judging how far the selected peak is from the end of the run):

* guards: ``best_split == "val_iid"`` in the checkpoint (otherwise ResumeError 6: an OOD result without a
  fair checkpoint choice is void); ``validate_track(..., purpose="eval")``; ``ood_ext`` only with
  ``--allow-restricted-eval`` (otherwise exit 4); the tile manifest must be the one the run was trained on
  (``derived.json`` sha256, otherwise ResumeError 6);
* inference: FP16 autocast on CUDA (precision lock) + ``torch.inference_mode``, no augmentation (only the
  uint8 -> normalised float conversion of ``GpuPairAugment(train=False)``), prediction of
  :meth:`DamageMetrics.predict`;
* outputs (no pixel predictions are ever written):

  - ``per_tile_counts.parquet`` (``per_tile_counts_last.parquet``): one row per tile with
    ``tile_id, raw_id, event, event_type, split``, the 4x4 confusion counts ``c_<gt><pred>`` and the tile's
    ``score, F1_loc, F1_dmg`` (NaN where undefined) — the input of cluster bootstraps and OOD analyses;
  - ``eval_summary.json`` (``eval_summary_last.json``) = ``{split: {global, per_event, n_tiles, n_raw}}``,
    ``global`` / ``per_event[e]`` = :func:`metrics_from_confusion` + ``confusion`` + ``F1_intact``,
    ``F1_damaged``, ``F1_destroyed``;
  - ``eval_state.json``: per checkpoint the freshness key (checkpoint sha256, step, manifest / splits
    sha256, evaluation schema version) and the evaluated splits.

A split whose results are fresh for the current checkpoint file is skipped (``--force`` recomputes), so
``run_matrix`` can re-run the command after a session kill at no cost.

Exit codes: 0 OK, 2 environment, 3 data, 4 license, 6 checkpoint/selection/manifest, 1 unexpected.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dmgcd.checkpoint import load_checkpoint
from dmgcd.config import dataclass_from_dict
from dmgcd.data.augmentations import GpuPairAugment, load_aug_config
from dmgcd.data.loaders import LoaderSpec, build_eval_loader, to_device
from dmgcd.data.tables import atomic_write_parquet, read_parquet
from dmgcd.errors import CliResult, DataIntegrityError, EnvironmentPreconditionError, LicenseTrackError, ResumeError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.licenses import validate_track
from dmgcd.logging_utils import setup_logging
from dmgcd.metrics import DamageMetrics, metrics_from_confusion
from dmgcd.models.registry import build_model
from dmgcd.research_metrics import research_metrics
from dmgcd.precision import load_precision_lock

__all__ = [
    "EVAL_SCHEMA_VERSION",
    "EVAL_SPLITS",
    "CHECKPOINTS",
    "COUNT_COLUMNS",
    "CLASS_NAMES",
    "summary_name",
    "per_tile_name",
    "named_metrics",
    "tile_confusions",
    "summarise_tiles",
    "eval_is_fresh",
    "main",
]

log = logging.getLogger(__name__)

EVAL_SCHEMA_VERSION = 1
EVAL_SPLITS = ("val_iid", "test_iid", "ood_test", "ood_ext")
CHECKPOINTS = ("best", "last")
COUNT_COLUMNS = [f"c_{g}{p}" for g in range(4) for p in range(4)]
CLASS_NAMES = ("intact", "damaged", "destroyed")
META_COLUMNS = ["tile_id", "raw_id", "event", "event_type", "split"]
STATE_FILE = "eval_state.json"


def summary_name(tag: str) -> str:
    """``eval_summary.json`` for ``best`` (the spec's file), ``eval_summary_<tag>.json`` otherwise."""
    return "eval_summary.json" if tag == "best" else f"eval_summary_{tag}.json"


def per_tile_name(tag: str) -> str:
    """``per_tile_counts.parquet`` for ``best``, ``per_tile_counts_<tag>.parquet`` otherwise."""
    return "per_tile_counts.parquet" if tag == "best" else f"per_tile_counts_{tag}.parquet"


def named_metrics(conf: Any) -> dict[str, Any]:
    """:func:`metrics_from_confusion` + ``confusion`` (nested list) + per-class ``F1_intact/damaged/destroyed`` +
    ``research``: the research-protocol metrics of :func:`dmgcd.research_metrics.research_metrics` (F1_any_damage,
    F1_destroyed / F1_damaged_aux undefined without GT positives, official BRIGHT IoU / mIoU / F1_clf, supports)."""
    c = np.asarray(conf, dtype=np.int64).reshape(4, 4)
    res = metrics_from_confusion(torch.as_tensor(c))
    res["confusion"] = c.tolist()
    for name, value in zip(CLASS_NAMES, res["F1_c"]):
        res[f"F1_{name}"] = value
    res["research"] = research_metrics(c)
    return res


def tile_confusions(pred: torch.Tensor, gt: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Per-sample 4x4 confusion ``(B, 4, 4)`` int64 ``[gt, pred]`` (pixels with ``ignore_index`` dropped)."""
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"pred {tuple(pred.shape)} and gt {tuple(gt.shape)} must both be (B, H, W)")
    b = pred.shape[0]
    valid = gt != ignore_index
    sample = torch.arange(b, device=pred.device).view(b, 1, 1).expand_as(gt)
    idx = (sample * 16 + gt.long() * 4 + pred.long())[valid]
    return torch.bincount(idx, minlength=16 * b).view(b, 4, 4)


def _tile_metrics(counts: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    score, f1_loc, f1_dmg = [], [], []
    for row in counts:
        m = metrics_from_confusion(torch.as_tensor(row.reshape(4, 4)))
        f1_loc.append(m["F1_loc"])
        f1_dmg.append(m["F1_dmg"])
        undefined = m["pixels"] == 0 or (np.isnan(m["F1_loc"]) and np.isnan(m["F1_dmg"]))
        score.append(float("nan") if undefined else m["score"])
    return score, f1_loc, f1_dmg


def summarise_tiles(df: pd.DataFrame) -> dict[str, Any]:
    """``{global, per_event, n_tiles, n_raw}`` of one split from its per-tile rows."""
    counts = df[COUNT_COLUMNS].to_numpy(dtype=np.int64)
    per_event: dict[str, Any] = {}
    for event, g in df.groupby("event", sort=True):
        m = named_metrics(g[COUNT_COLUMNS].to_numpy(dtype=np.int64).sum(axis=0))
        m.update({"n_tiles": int(len(g)), "n_raw": int(g["raw_id"].nunique()), "event_type": str(g["event_type"].iloc[0])})
        per_event[str(event)] = m
    return {"global": named_metrics(counts.sum(axis=0)), "per_event": per_event, "n_tiles": int(len(df)), "n_raw": int(df["raw_id"].nunique())}


def _freshness_key(ckpt: Path, ck: dict[str, Any], manifest: Path, splits_file: Path) -> dict[str, Any]:
    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": sha256_file(ckpt),
        "step": int(ck["step"]),
        "config_hash": ck.get("config_hash"),
        "manifest_sha256": sha256_file(manifest),
        "splits_sha256": sha256_file(splits_file) if splits_file.is_file() else None,
        "schema": EVAL_SCHEMA_VERSION,
    }


def _read_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / STATE_FILE
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        log.warning("%s unreadable (%s): all evaluations will be recomputed", path, exc)
        return {}


def eval_is_fresh(run_dir: Path, tag: str, splits: list[str]) -> bool:
    """True when ``eval_state.json`` lists all ``splits`` for ``tag``, the outputs exist and the checkpoint
    file still has the recorded sha256 (cheap pre-check used by ``run_matrix``; ``main`` re-checks fully)."""
    run_dir = Path(run_dir)
    entry = _read_state(run_dir).get(tag)
    ckpt = run_dir / f"{tag}.pt"
    if not entry or not ckpt.is_file() or not (run_dir / summary_name(tag)).is_file() or not (run_dir / per_tile_name(tag)).is_file():
        return False
    if not set(splits) <= set(entry.get("splits", {})):
        return False
    return entry.get("key", {}).get("checkpoint_sha256") == sha256_file(ckpt)


def _train_config(ck: dict[str, Any], tiles_root: Path | None) -> Any:
    from dmgcd.train import TrainConfig

    names = {f.name for f in dataclasses.fields(TrainConfig)}
    data = {k: v for k, v in dict(ck["config"]).items() if k in names}
    if tiles_root is not None:
        data["tiles_root"] = str(tiles_root)
    return dataclass_from_dict(TrainConfig, data)


def _device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if arg.startswith("cuda") and not torch.cuda.is_available():
        raise EnvironmentPreconditionError(f"--device {arg} but CUDA is not available", context={"device": arg})
    if not (arg == "cpu" or arg.startswith("cuda")):
        raise EnvironmentPreconditionError(f"--device must be auto, cpu or cuda:N, got {arg!r}", context={"device": arg})
    return torch.device(arg)


class _Evaluator:
    """Model + normalisation + loaders of one checkpoint."""

    def __init__(self, run_dir: Path, ck: dict[str, Any], cfg: Any, args: argparse.Namespace, device: torch.device) -> None:
        self.run_dir, self.cfg, self.args, self.device = run_dir, cfg, args, device
        derived_path = run_dir / "derived.json"
        if not derived_path.is_file():
            raise ResumeError(f"{derived_path} missing: cannot rebuild the model of {run_dir}", context={"run_dir": str(run_dir)})
        derived = json.loads(derived_path.read_text(encoding="utf-8"))
        model_cfg = dataclasses.replace(cfg, pretrained=False)  # weights come from the checkpoint, never downloaded
        self.model = build_model(model_cfg, bldg_prior=float(derived["bldg_prior"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.amp = load_precision_lock(require=True) if device.type == "cuda" else None
        aug_cfg = load_aug_config(cfg.path(cfg.aug))
        if args.num_workers is not None:
            aug_cfg.loader.num_workers = int(args.num_workers)
        if args.batch_size is not None:
            aug_cfg.loader.eval_batch_size = int(args.batch_size)
        self.aug_cfg = aug_cfg
        stats = json.loads(cfg.stats_path().read_text(encoding="utf-8"))
        # normalisation exactly as in training: ImageNet statistics for pre iff the run used pretrained weights
        self.gpu_aug = GpuPairAugment(aug_cfg, stats, use_imagenet_norm=bool(cfg.pretrained), seed=0, device=device)

    def run_split(self, split: str, manifest: Path) -> pd.DataFrame:
        spec = LoaderSpec(tiles_root=self.cfg.tiles_dir(), manifest=manifest, eval_splits=[split],
                          allow_ood=split == "ood_test", allow_restricted=split == "ood_ext", return_meta=True)
        loader = build_eval_loader(self.aug_cfg, spec, 0, 1, int(self.args.procs_per_node), 0)
        metrics = DamageMetrics(tau=0.5, device=self.device)
        rows: list[dict[str, Any]] = []
        counts: list[np.ndarray] = []
        t0 = time.monotonic()
        with torch.inference_mode():
            for raw in loader:
                meta = raw["meta"]
                batch = self.gpu_aug(to_device(raw, self.device), train=False)
                if self.amp is not None:
                    with torch.autocast(device_type="cuda", dtype=self.amp):
                        out = self.model(batch["pre"], batch["post"])
                else:
                    out = self.model(batch["pre"], batch["post"])
                metrics.update(out, batch["mask"])
                counts.append(tile_confusions(metrics.predict(out), batch["mask"]).reshape(-1, 16).cpu().numpy())
                n = len(meta["tile_id"])
                rows += [{k: str(meta[k][i]) for k in META_COLUMNS} for i in range(n)]
        if not rows:
            raise DataIntegrityError(f"split {split}: the loader yielded no tiles ({manifest})", context={"split": split})
        df = pd.DataFrame(rows, columns=META_COLUMNS)
        mat = np.concatenate(counts, axis=0)
        for j, col in enumerate(COUNT_COLUMNS):
            df[col] = mat[:, j].astype(np.int64)
        if not np.array_equal(mat.sum(axis=0).reshape(4, 4), metrics.confusion().numpy()):
            raise DataIntegrityError(f"split {split}: per-tile confusions do not add up to the global DamageMetrics matrix",
                                     context={"split": split})
        df["score"], df["F1_loc"], df["F1_dmg"] = _tile_metrics(mat)
        log.info("evaluated %s on %s: %d tiles in %.1f s", self.run_dir.name, split, len(df), time.monotonic() - t0)
        return df


def _evaluate_checkpoint(run_dir: Path, tag: str, splits: list[str], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    ckpt = run_dir / f"{tag}.pt"
    ck = load_checkpoint(ckpt, map_location="cpu")
    if ck.get("best_split") != "val_iid":
        raise ResumeError(
            f"{ckpt}: best_split is {ck.get('best_split')!r}, expected 'val_iid' — wynik OOD bez uczciwego wyboru checkpointu jest nieważny",
            context={"checkpoint": str(ckpt), "best_split": ck.get("best_split")},
        )
    cfg = _train_config(ck, args.tiles_root)
    validate_track(cfg.track, list(cfg.sources), allow_restricted_eval=bool(args.allow_restricted_eval), purpose="eval")
    manifest = cfg.manifest_path()
    derived_path = run_dir / "derived.json"
    if derived_path.is_file():
        trained_on = json.loads(derived_path.read_text(encoding="utf-8")).get("manifest_sha256")
        current = sha256_file(manifest)
        if trained_on is not None and trained_on != current:
            raise ResumeError(
                f"{run_dir} was trained on manifest sha256 {trained_on}, {manifest} has {current}: splits may differ",
                context={"trained_on": trained_on, "current": current, "manifest": str(manifest)},
            )
    key = _freshness_key(ckpt, ck, manifest, cfg.splits_path())
    state = _read_state(run_dir)
    entry = state.get(tag, {})
    summary_path, tiles_path = run_dir / summary_name(tag), run_dir / per_tile_name(tag)
    reusable = not args.force and entry.get("key") == key and summary_path.is_file() and tiles_path.is_file()
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if reusable else {}
    tiles = read_parquet(tiles_path) if reusable else pd.DataFrame(columns=[*META_COLUMNS, *COUNT_COLUMNS])
    done = set(entry.get("splits", {})) if reusable else set()
    todo = [s for s in splits if s not in done or s not in summary]
    skipped = [s for s in splits if s not in todo]
    if skipped:
        log.info("%s %s: fresh results reused for %s", run_dir.name, tag, skipped)
    if todo:
        ev = _Evaluator(run_dir, ck, cfg, args, device)
        split_entries = dict(entry.get("splits", {})) if reusable else {}
        for split in todo:
            man = Path(args.restricted_manifest) if split == "ood_ext" and args.restricted_manifest is not None else manifest
            df = ev.run_split(split, man)
            tiles = pd.concat([tiles[tiles["split"] != split], df], ignore_index=True) if len(tiles) else df
            summary[split] = summarise_tiles(df)
            split_entries[split] = {"n_tiles": int(len(df)), "evaluated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
            atomic_write_parquet(tiles.reset_index(drop=True), tiles_path)
            atomic_write_json(summary_path, summary)
            state = _read_state(run_dir)
            state[tag] = {"key": key, "splits": split_entries}
            atomic_write_json(run_dir / STATE_FILE, state)
    return {"checkpoint": tag, "step": int(ck["step"]), "evaluated": todo, "reused": skipped,
            "results": {s: {k: summary[s]["global"][k] for k in ("score", "F1_loc", "F1_dmg")} | {"n_tiles": summary[s]["n_tiles"]} for s in splits}}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.evaluate_run", description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--splits", default="val_iid,test_iid,ood_test")
    p.add_argument("--checkpoints", default="best", help="comma list of best,last")
    p.add_argument("--allow-restricted-eval", action="store_true", help="required for ood_ext (restricted sources)")
    p.add_argument("--restricted-manifest", type=Path, default=None, help="manifest holding the ood_ext tiles (default: the run's manifest)")
    p.add_argument("--tiles-root", type=Path, default=None, help="tiles directory if it moved since training (manifest/stats/splits follow)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda:N")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--procs-per-node", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=None, help="evaluation batch (default: loader.eval_batch_size of the aug config)")
    p.add_argument("--force", action="store_true", help="recompute even when the results are fresh")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("run-dir", command="evaluate_run")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise ResumeError(f"run dir not found: {run_dir}", context={"run_dir": str(run_dir)})
    setup_logging(run_dir / "eval_logs", args.log_level)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    bad = [s for s in splits if s not in EVAL_SPLITS]
    if not splits or bad:
        raise ValueError(f"--splits must be a non-empty subset of {EVAL_SPLITS}, got {splits}")
    if "ood_ext" in splits and not args.allow_restricted_eval:
        raise LicenseTrackError("ood_ext (restricted sources) requires --allow-restricted-eval", context={"splits": splits})
    tags = [t.strip() for t in str(args.checkpoints).split(",") if t.strip()]
    if not tags or any(t not in CHECKPOINTS for t in tags):
        raise ValueError(f"--checkpoints must be a non-empty subset of {CHECKPOINTS}, got {tags}")
    device = _device(str(args.device))
    results = [_evaluate_checkpoint(run_dir, tag, splits, args, device) for tag in tags]
    summary = [f"evaluate_run {run_dir.name}: device {device}"]
    for r in results:
        for split, m in r["results"].items():
            summary.append(f"  {r['checkpoint']:>4} (step {r['step']}) {split:<9} score {m['score']:.4f} F1_loc {m['F1_loc']:.4f} "
                           f"F1_dmg {m['F1_dmg']:.4f} ({m['n_tiles']} tiles{', reused' if split in r['reused'] else ''})")
    return CliResult(status="OK", details={"run_dir": str(run_dir), "splits": splits, "checkpoints": results}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
