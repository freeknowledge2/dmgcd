"""eF1-DD evaluation for DMGCD 2.0 models (protocol 2.0 primary metric), usable from the trainer and as a CLI.

Pipeline: ``authorize`` (access lock) -> per-tile pixel confusion (4x4, GT 255 ignored), GT component counts and
object confusion -> rank-local per-tile records -> gathered on all ranks and de-duplicated by tile id -> per-event
sums -> :func:`dmgcd.metrics_v2.event_table` (eF1-DD support rule, ``K`` components) -> :func:`macro_summary`.
Only integer counts cross ranks; metrics are computed once from the summed counts. Per-tile counts are written as
CSV (counts only, never pixel predictions).

Under DDP each rank evaluates tiles ``rank::world_size`` (no padding, so no tile is counted twice).

CLI (checkpoint written by :mod:`dmgcd.v2.train`)::

    python -m dmgcd.v2.evaluate --checkpoint RUN/last.pt --data-root BRIGHT --split-list val.txt --split-name val_iid \
        --purpose monitoring --phase campaign1 --access-log LOG.jsonl --out RUN/eval_val_last
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dmgcd.access_lock import authorize, check_events, file_sha256, load_policy
from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.metrics_v2 import EventAccumulator, component_counts, confusion_from_arrays, event_table, macro_summary, object_confusion
from dmgcd.models.bright_unet import bright_input
from dmgcd.v2.models import build_model
from dmgcd.platform_utils import project_root
from dmgcd.v2.data import BrightRawDataset, event_of, read_id_list
from dmgcd.v2.dist import DistInfo, all_gather_objects, destroy, init_from_env

__all__ = ["COUNT_COLUMNS", "tile_record", "evaluate", "aggregate_records", "summarise", "records_to_csv", "bright_predict", "v2_predict"]

log = logging.getLogger(__name__)

COUNT_COLUMNS = [f"c{g}{p}" for g in range(4) for p in range(4)]
OBJ_COLUMNS = [f"o{g}{p}" for g in range(4) for p in range(4)]
PredictFn = Callable[[torch.nn.Module, dict[str, torch.Tensor]], torch.Tensor]


def v2_predict(model: torch.nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """``dmg`` logits ``(B,4,H,W)`` of any :mod:`dmgcd.v2.models` model (FP16 autocast on CUDA, FP32 on CPU)."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=batch["pre"].device.type == "cuda"):
        return model(batch["pre"], batch["post"])["dmg"]


def bright_predict(model: torch.nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Logits ``(B,4,H,W)`` of the official UNet for a device batch (FP16 autocast on CUDA, FP32 on CPU)."""
    x = bright_input(batch["pre"], batch["post"])
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(x)


def tile_record(tile_id: str, event: str, gt: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Integer counts of one tile: 16 pixel confusions, 16 object confusions, GT components per class 1..3."""
    conf = confusion_from_arrays(gt, pred).reshape(-1)
    oc, info = object_confusion(gt, pred, conditional=True)
    cc = component_counts(gt)
    rec: dict[str, Any] = {"tile_id": tile_id, "event": event}
    rec.update({k: int(v) for k, v in zip(COUNT_COLUMNS, conf)})
    rec.update({k: int(v) for k, v in zip(OBJ_COLUMNS, oc.reshape(-1))})
    rec.update({"comp1": int(cc[1]), "comp2": int(cc[2]), "comp3": int(cc[3]), "n_border": int(info["n_border"])})
    return rec


@torch.inference_mode()
def evaluate(model: torch.nn.Module, dataset: BrightRawDataset, device: torch.device, info: DistInfo, *,
             predict: PredictFn = v2_predict, batch_size: int = 4, num_workers: int = 2) -> list[dict[str, Any]]:
    """Per-tile records of ``dataset`` gathered from all ranks, sorted by tile id (identical on every rank).

    The model is put in eval mode and restored to its previous mode afterwards.

    Raises:
        DataIntegrityError: duplicate tile ids across ranks (would double count).
    """
    was_training = model.training
    model.eval()
    shard = Subset(dataset, list(range(info.rank, len(dataset), info.world_size)))
    loader = DataLoader(shard, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=False)
    local: list[dict[str, Any]] = []
    for batch in loader:
        dev_batch = {k: batch[k].to(device, non_blocking=True) for k in ("pre", "post")}
        pred = predict(model, dev_batch).float().argmax(dim=1).cpu().numpy().astype(np.uint8)
        gt = batch["mask"].numpy()
        for i in range(pred.shape[0]):
            local.append(tile_record(batch["tile_id"][i], batch["event"][i], gt[i], pred[i]))
    model.train(was_training)
    merged = [r for part in all_gather_objects(local, info) for r in part]  # type: ignore[union-attr]
    ids = [r["tile_id"] for r in merged]
    if len(set(ids)) != len(ids) or len(ids) != len(dataset):
        raise DataIntegrityError(f"evaluation gathered {len(ids)} records ({len(set(ids))} unique) for {len(dataset)} tiles",
                                 context={"records": len(ids), "unique": len(set(ids)), "tiles": len(dataset)})
    return sorted(merged, key=lambda r: r["tile_id"])


def aggregate_records(records: Sequence[Mapping[str, Any]]) -> EventAccumulator:
    """Per-event sums of tile records."""
    acc = EventAccumulator()
    for r in records:
        conf = np.array([r[k] for k in COUNT_COLUMNS], np.int64)
        obj = np.array([r[k] for k in OBJ_COLUMNS], np.int64)
        acc.add_counts(r["event"], conf, {1: r["comp1"], 2: r["comp2"], 3: r["comp3"]}, conf_obj=obj)
        acc.border[r["event"]] = acc.border.get(r["event"], 0) + int(r.get("n_border", 0))
    return acc


def summarise(records: Sequence[Mapping[str, Any]], *, min_components: int = 50) -> dict[str, Any]:
    """``{"events": event_table rows, "macro": macro_summary, "n_tiles", "min_components"}``."""
    rows = event_table(aggregate_records(records), min_components=min_components)
    return {"events": rows, "macro": macro_summary(rows), "n_tiles": len(records), "min_components": min_components}


def records_to_csv(records: Sequence[Mapping[str, Any]]) -> str:
    """CSV text of tile records (header from the first record)."""
    if not records:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m dmgcd.v2.evaluate", description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--split-list", type=Path, required=True)
    ap.add_argument("--split-name", required=True, help="name in the access policy, e.g. val_iid, test_iid, fold_A")
    ap.add_argument("--purpose", required=True, help="e.g. monitoring, exploratory_report, h1_decision")
    ap.add_argument("--phase", required=True, help="e.g. campaign1")
    ap.add_argument("--policy", type=Path, default=project_root() / "configs" / "v2" / "access_policy.json")
    ap.add_argument("--access-log", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="split manifest (required when the policy pins a sha256)")
    ap.add_argument("--min-components", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


@cli_entry("out", command="eval_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Authorize, evaluate a B-REDUCED checkpoint and write per-tile counts, event table and macro summary."""
    a = _parse(list(sys.argv[1:] if argv is None else argv))
    info, device = init_from_env(a.device)
    try:
        ids = read_id_list(a.split_list)
        policy = load_policy(a.policy)
        check_events(policy, {event_of(i) for i in ids}, split=a.split_name)  # content lock before anything is loaded
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model_hash = f"{ck['config_hash']}:{file_sha256(a.checkpoint)}"
        entry = None
        if info.main:
            entry = authorize(policy, split=a.split_name, purpose=a.purpose, phase=a.phase,
                              model_hash=model_hash, log_path=a.access_log, manifest_path=a.manifest)
        entry = all_gather_objects(entry, info)[0]
        model = build_model({**ck["config"], "encoder_weights": None})  # weights come from the checkpoint itself
        model.load_state_dict(ck["model"], strict=True)
        model = model.to(device).to(memory_format=torch.channels_last)
        ds = BrightRawDataset(a.data_root, ids, train=False)
        records = evaluate(model, ds, device, info, batch_size=a.batch_size, num_workers=a.num_workers)
        summary = summarise(records, min_components=a.min_components)
        summary.update({"checkpoint": str(a.checkpoint), "model_hash": model_hash, "step": int(ck["step"]),
                        "split_name": a.split_name, "purpose": a.purpose, "phase": a.phase, "access": entry,
                        "split_list_sha256": file_sha256(a.split_list)})
        if info.main:
            a.out.mkdir(parents=True, exist_ok=True)
            atomic_write_text(a.out / "per_tile_counts.csv", records_to_csv(records))
            atomic_write_json(a.out / "eval_summary.json", summary)
        m = summary["macro"]
        return CliResult(status="OK", details={k: m[k] for k in ("eF1_DD", "n_events_primary", "FAR_DD_noDamageEvents")},
                         summary=[f"{a.split_name} step {ck['step']}: eF1-DD {m['eF1_DD']:.4f} over {m['n_events_primary']} events"])
    finally:
        destroy(info)


if __name__ == "__main__":
    raise SystemExit(main())
