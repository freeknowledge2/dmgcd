"""Dataset lock: training and evaluation of campaign runs only on an approved, frozen dataset and fold lists.

``configs/v2/dataset_lock.json`` (written by ``tools/research_v2/freeze_folds_v2.py``, committed after review):

* ``status`` must be ``"FROZEN"``;
* ``dataset_manifest_sha256``: sha256 of ``DATASET_MANIFEST.json`` produced by ``tools/research_v2/prepare_bright_v2.py``;
* ``lists``: ``{sha256: {"name": "fold_T", "role": "train" | "selection" | "decision"}}`` of the fold tile lists.

:func:`verify_run_inputs` is called by the trainer before any model is built: the train list must have role
``train``, the validation list role ``selection`` (fold B lists have role ``decision`` and are refused by the
trainer in every phase); the data root must hold the manifest with the locked sha256, and a deterministic sample of
files is re-hashed against the manifest (``verify_files`` files, 0 = skip).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from dmgcd.errors import DataIntegrityError, DataLeakError
from dmgcd.io_utils import sha256_file
from dmgcd.v2.packed import sha256 as packed_sha256

__all__ = ["MANIFEST_NAME", "load_lock", "verify_run_inputs"]

MANIFEST_NAME = "DATASET_MANIFEST.json"


def load_lock(path: Path) -> dict[str, Any]:
    """Read and validate the lock file.

    Raises:
        DataIntegrityError: missing file, invalid JSON or status other than FROZEN.
    """
    p = Path(path)
    if not p.is_file():
        raise DataIntegrityError(f"dataset lock not found: {p}; training requires a frozen dataset", context={"path": str(p)})
    lock = json.loads(p.read_text(encoding="utf-8"))
    if lock.get("status") != "FROZEN":
        raise DataIntegrityError(f"dataset lock {p} has status {lock.get('status')!r}, expected 'FROZEN'", context={"path": str(p)})
    for key in ("dataset_manifest_sha256", "lists"):
        if not lock.get(key):
            raise DataIntegrityError(f"dataset lock {p} lacks {key!r}", context={"path": str(p)})
    return lock


def verify_run_inputs(lock_path: Path, *, data_root: Path, train_list: Path, val_list: Path | None,
                      verify_files: int = 64) -> dict[str, Any]:
    """Check a run's inputs against the lock; returns a record for the run manifest.

    Raises:
        DataIntegrityError: manifest missing or sha256 mismatch, unlisted tile list, file hash mismatch.
        DataLeakError: a decision-fold list used for training or validation, or a list used outside its role.
    """
    lock = load_lock(lock_path)
    manifest = Path(data_root) / MANIFEST_NAME
    if not manifest.is_file():
        raise DataIntegrityError(f"{manifest} not found: the data root is not a prepared dataset", context={"path": str(manifest)})
    msha = sha256_file(manifest)
    if msha != lock["dataset_manifest_sha256"]:
        raise DataIntegrityError(f"{manifest} sha256 {msha[:12]}... != locked {lock['dataset_manifest_sha256'][:12]}...",
                                 context={"path": str(manifest)})
    rec: dict[str, Any] = {"lock": str(lock_path), "lock_sha256": sha256_file(Path(lock_path)), "dataset_manifest_sha256": msha}
    for lst, role in ((train_list, "train"), (val_list, "selection")):
        if lst is None:
            continue
        h = sha256_file(Path(lst))
        entry = lock["lists"].get(h)
        if entry is None:
            raise DataIntegrityError(f"tile list {lst} (sha256 {h[:12]}...) is not in the dataset lock", context={"path": str(lst)})
        if entry["role"] == "decision":
            raise DataLeakError(f"tile list {lst} is the decision fold {entry['name']!r}; it is never used by the trainer",
                                context={"path": str(lst), "name": entry["name"]})
        if entry["role"] != role:
            raise DataLeakError(f"tile list {lst} has role {entry['role']!r} in the lock, used here as {role!r}",
                                context={"path": str(lst), "name": entry["name"]})
        rec[f"{role}_list"] = {"name": entry["name"], "sha256": h}
    if verify_files > 0:
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        idx = np.random.default_rng(0).choice(len(files), size=min(verify_files, len(files)), replace=False)
        for i in sorted(int(j) for j in idx):
            f = files[i]
            got = packed_sha256(Path(data_root), f["path"])  # loose file or ZIP pack member, same bytes
            if got != f["sha256"]:
                raise DataIntegrityError(f"{f['path']}: sha256 {got[:12]}... != manifest {f['sha256'][:12]}...", context={"path": f["path"]})
        rec["files_verified"] = len(idx)
    return rec
