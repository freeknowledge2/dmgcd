"""Experiment E1 (``RESEARCH_PROTOCOL.md`` 1.1): the published BRIGHT UNet evaluated on dmgcd's official test tiles.

Question: is the G2 gap of the *damaged* class (IoU 0.204 vs 0.39 in the literature) caused by the dmgcd pipeline,
or by the test set (11 R-core events instead of the 14 events of the literature)? The published UNet answers it
without any training: if the reference model itself stays below the G2 threshold on the same tiles, the threshold
was not attainable on this test set.

``python -m dmgcd.bright_reference fetch --out <dir> [--record 15349462] [--file KEY] [--member PATH] [--dest <dir>]``
    Lists the Zenodo record (REST API), picks the UNet checkpoint of the standard ML split (or the given ``--file`` /
    ``--member``), downloads it with an md5 check, extracts it from a zip if needed and writes
    ``<out>/weights_source.json`` (record, file, md5, sha256, Zenodo license id) and ``<out>/zenodo_files.json``.
``python -m dmgcd.bright_reference eval --weights <file.pth> --tiles-root <dir> --manifest <parquet> --out <dir>
    --allow-restricted-eval``
    Runs the reference on the ``test_iid`` tiles of the relabelled official manifest (``dmgcd.data.official_split``):
    input as in the official code (pre RGB and SAR replicated to 3 channels, ImageNet mean/std on 0..255), forward under
    FP16 autocast on CUDA, logits ``.float()``, prediction ``argmax`` over 4 classes, no TTA. Writes
    ``<out>/per_tile.parquet`` (tile_id, raw_id, event, split, 16 confusion counts), ``<out>/metrics.json`` (pooled
    protocol metrics + per event) and ``<out>/provenance.json``. The decision is taken by ``python -m dmgcd.gates e1``.

License: the published weights are trained on all 14 BRIGHT events, including the restricted ones (registry entry
``bright_official_weights``, ``research_ok: restricted``), so ``eval`` requires ``--allow-restricted-eval``.
Exit codes as in CLAUDE.md: 2 no GPU with ``--require-gpu``, 3 bad weights / data, 4 license, 5 disk, 9 Zenodo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dmgcd.data.dataset import BrightTileDataset
from dmgcd.data.tables import atomic_write_parquet
from dmgcd.disk import require_free_gb
from dmgcd.errors import CliResult, DataIntegrityError, EnvironmentPreconditionError, RemoteIOError, cli_entry
from dmgcd.io_utils import atomic_write_json, sha256_file
from dmgcd.licenses import validate_track, write_provenance
from dmgcd.logging_utils import setup_logging
from dmgcd.models.bright_unet import bright_input, load_bright_unet
from dmgcd.research_metrics import COUNT_COLUMNS, research_metrics

__all__ = ["ZENODO_RECORD", "SOURCES", "pick_unet_file", "pick_unet_member", "confusion_per_tile", "evaluate", "main"]

log = logging.getLogger(__name__)

ZENODO_RECORD = "15349462"
ZENODO_API = "https://zenodo.org/api/records/{record}"
SOURCES = ["bright:@rcore", "bright_official_weights", "bright_benchmark_code"]
_UNET = re.compile(r"(?<![a-z])unet(?![a-z])", re.IGNORECASE)
_NOT_PLAIN_UNET = re.compile(r"siam|attn|deeplab|crnn|changeos|damageformer|mamba", re.IGNORECASE)
_WEIGHT_SUFFIX = (".pth", ".pt", ".ckpt", ".bin")


# ------------------------------------------------------------------------------------------ fetch
def _is_plain_unet(name: str) -> bool:
    base = name.replace("\\", "/")
    return bool(_UNET.search(base)) and not _NOT_PLAIN_UNET.search(base)


def pick_unet_file(files: Sequence[dict[str, Any]], key: str | None = None) -> dict[str, Any]:
    """Choose the record file holding the plain UNet (a weights file or an archive).

    Args:
        files: ``files`` of the Zenodo REST record (each with ``key``).
        key: explicit file key (wins).

    Raises:
        DataIntegrityError: no candidate, or several and no ``key`` (the message lists them).
    """
    keys = [str(f.get("key", "")) for f in files]
    if key is not None:
        for f in files:
            if f.get("key") == key:
                return dict(f)
        raise DataIntegrityError(f"file {key!r} not in the record; files: {keys}", context={"files": keys})
    unet = [f for f in files if _is_plain_unet(str(f.get("key", "")))]
    if len(unet) == 1:
        return dict(unet[0])
    archives = [f for f in files if str(f.get("key", "")).lower().endswith(".zip")]
    if not unet and len(archives) == 1:
        return dict(archives[0])
    raise DataIntegrityError(f"cannot pick the UNet file unambiguously ({len(unet)} UNet candidates); pass --file. Files: {keys}",
                             context={"files": keys, "unet_candidates": [f.get("key") for f in unet]})


def pick_unet_member(names: Sequence[str], member: str | None = None) -> str:
    """Choose the UNet weights inside an archive; prefers paths mentioning the standard ML split.

    Raises:
        DataIntegrityError: no candidate, or still ambiguous (pass ``--member``).
    """
    if member is not None:
        if member not in names:
            raise DataIntegrityError(f"member {member!r} not in the archive", context={"members": list(names)[:50]})
        return member
    cands = [n for n in names if n.lower().endswith(_WEIGHT_SUFFIX) and _is_plain_unet(n)]
    if len(cands) > 1:
        std = [n for n in cands if re.search(r"standard", n, re.IGNORECASE)]
        cands = std or cands
    if len(cands) != 1:
        raise DataIntegrityError(f"cannot pick the UNet weights in the archive ({len(cands)} candidates); pass --member",
                                 context={"candidates": cands[:20], "weights_files": [n for n in names if n.lower().endswith(_WEIGHT_SUFFIX)][:50]})
    return cands[0]


def _http_json(url: str, retries: int = 4) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RemoteIOError(f"GET {url} failed after {retries} attempts: {last}", context={"url": url})


def _download(url: str, dest: Path, md5: str | None, size: int | None, retries: int = 4) -> Path:
    if size:
        require_free_gb(dest.parent, size / 1e9)
    tmp = dest.with_name(dest.name + ".tmp")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            h = hashlib.md5()
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    h.update(chunk)
                    f.write(chunk)
            if md5 is not None and h.hexdigest() != md5:
                raise RemoteIOError(f"md5 mismatch for {url}: got {h.hexdigest()}, expected {md5}", context={"url": url})
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise RemoteIOError(f"download of {url} failed after {retries} attempts: {last}", context={"url": url, "dest": str(dest)})


def fetch(out: Path, dest: Path, record: str = ZENODO_RECORD, file_key: str | None = None, member: str | None = None,
          get_json: Callable[[str], dict[str, Any]] = _http_json,
          download: Callable[[str, Path, str | None, int | None], Path] = _download) -> dict[str, Any]:
    """Download the published UNet weights; returns (and writes) ``weights_source.json``."""
    rec = get_json(ZENODO_API.format(record=record))
    files = rec.get("files") or []
    atomic_write_json(out / "zenodo_files.json", [{"key": f.get("key"), "size": f.get("size"), "checksum": f.get("checksum")} for f in files])
    f = pick_unet_file(files, file_key)
    url = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("content")
    if not url:
        raise RemoteIOError(f"record file {f.get('key')} has no download link", context={"file": f.get("key")})
    checksum = str(f.get("checksum") or "")
    md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
    dest.mkdir(parents=True, exist_ok=True)
    path = download(url, dest / Path(str(f["key"])).name, md5, f.get("size"))
    chosen_member = None
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            chosen_member = pick_unet_member(z.namelist(), member)
            info = z.getinfo(chosen_member)
            require_free_gb(dest, info.file_size / 1e9)
            target = dest / Path(chosen_member).name
            tmp = target.with_name(target.name + ".tmp")
            with z.open(chosen_member) as src, tmp.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            tmp.replace(target)
        path = target
    meta = rec.get("metadata") or {}
    lic = meta.get("license")
    src = {"record": record, "doi": rec.get("doi"), "title": meta.get("title"), "license": lic.get("id") if isinstance(lic, dict) else lic,
           "file": f.get("key"), "member": chosen_member, "md5_record": md5, "weights": str(path), "sha256": sha256_file(path)}
    atomic_write_json(out / "weights_source.json", src)
    return src


# ------------------------------------------------------------------------------------------ eval
def confusion_per_tile(pred: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """``(B, 16)`` int64 confusion counts ``c[gt*4 + pred]`` per tile; GT 255 is ignored.

    Raises:
        DataIntegrityError: GT values outside {0, 1, 2, 3, 255}.
    """
    bad = ~((mask <= 3) | (mask == 255))
    if bool(bad.any()):
        raise DataIntegrityError(f"mask values outside 0..3/255: {torch.unique(mask[bad]).tolist()[:10]}", context={})
    valid = mask != 255
    idx = torch.where(valid, mask * 4 + pred, torch.full_like(mask, 16))
    flat = idx.reshape(idx.shape[0], -1)
    out = torch.zeros(flat.shape[0], 17, dtype=torch.int64, device=flat.device)
    out.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int64))
    return out[:, :16].cpu().numpy()


def evaluate(weights: Path, tiles_root: Path, manifest: Path, split: str = "test_iid", batch_size: int = 8, num_workers: int = 2,
             device: str | None = None, tile_size: int = 512) -> pd.DataFrame:
    """Per-tile confusion counts of the reference model on ``split`` (see the module docstring for the protocol)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_bright_unet(weights, dev)
    ds = BrightTileDataset(tiles_root, manifest, [split], cpu_geom_aug=False, return_meta=True, allow_ood=split == "ood_test", tile_size=tile_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=False)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            pre, post, mask = batch["pre"].to(dev), batch["post"].to(dev), batch["mask"].to(dev)
            x = bright_input(pre, post)
            if dev.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
            else:
                logits = model(x)
            pred = logits.float().argmax(dim=1)
            counts = confusion_per_tile(pred, mask)
            meta = batch["meta"]
            for i in range(counts.shape[0]):
                rows.append({"tile_id": meta["tile_id"][i], "raw_id": meta["raw_id"][i], "event": meta["event"][i], "split": meta["split"][i],
                             **{c: int(v) for c, v in zip(COUNT_COLUMNS, counts[i])}})
    return pd.DataFrame(rows)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.bright_reference", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the published UNet weights from Zenodo")
    f.add_argument("--record", default=ZENODO_RECORD)
    f.add_argument("--file", default=None, help="explicit file key of the record")
    f.add_argument("--member", default=None, help="explicit path inside a zip archive")
    f.add_argument("--dest", type=Path, default=Path("/tmp/bright_weights"), help="download directory (outside /kaggle/working)")
    e = sub.add_parser("eval", help="per-tile confusion of the reference on the official test tiles")
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--tiles-root", type=Path, required=True)
    e.add_argument("--manifest", type=Path, required=True, help="relabelled official manifest (dmgcd.data.official_split)")
    e.add_argument("--split", default="test_iid")
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--num-workers", type=int, default=2)
    e.add_argument("--tile-size", type=int, default=512, help="tile side of the contract (512); tests use small tiles")
    e.add_argument("--require-gpu", action="store_true")
    e.add_argument("--allow-restricted-eval", action="store_true",
                   help="required: the published weights were trained on restricted BRIGHT events (registry: research_ok restricted)")
    for s in (f, e):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="bright_reference")
def main(argv: list[str]) -> CliResult:
    """CLI entry point."""
    args = _parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out, args.log_level)
    if args.cmd == "fetch":
        src = fetch(out, Path(args.dest), args.record, args.file, args.member)
        return CliResult(status="OK", details=src, summary=[f"weights {src['weights']} (sha256 {src['sha256'][:12]}…, license {src['license']})"])
    validate_track("research", SOURCES, allow_restricted_eval=args.allow_restricted_eval, purpose="eval")
    if args.require_gpu and not torch.cuda.is_available():
        raise EnvironmentPreconditionError("--require-gpu given but CUDA is not available", context={})
    t0 = time.time()
    df = evaluate(args.weights, args.tiles_root, args.manifest, args.split, args.batch_size, args.num_workers, tile_size=args.tile_size)
    atomic_write_parquet(df, out / "per_tile.parquet")
    pooled = research_metrics(df)
    per_event = {e: research_metrics(g) for e, g in df.groupby("event", sort=True)}
    payload = {"weights": str(args.weights), "weights_sha256": sha256_file(args.weights), "split": args.split, "n_tiles": int(len(df)),
               "n_scenes": int(df["raw_id"].nunique()), "pooled": pooled, "per_event": per_event, "eval_s": round(time.time() - t0, 1)}
    atomic_write_json(out / "metrics.json", payload)
    write_provenance(out, SOURCES, track="research")
    summary = [f"reference on {args.split}: IoU_damaged {pooled['IoU_damaged']:.4f}, mIoU {pooled['mIoU_official']:.4f}, F1_loc {pooled['F1_loc']:.4f}"]
    return CliResult(status="OK", details={k: v for k, v in payload.items() if k != "per_event"}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
