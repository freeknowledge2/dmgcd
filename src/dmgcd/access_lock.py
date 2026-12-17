"""Access lock for protected evaluation data of research protocol 2.0 (Phase 01, task P01-2/P01-8). CPU only.

Every evaluation of a 2.0 model calls :func:`authorize` before it reads labels of a split. The policy file
(``configs/v2/access_policy.json``) lists protected splits (decision fold ``B``, external holdouts) with the
purposes and phases in which access is allowed and the sha256 of their manifests. Denied requests raise
:class:`~dmgcd.errors.DataLeakError` (exit code 3). Allowed requests are appended to a JSON-lines access log; a
holdout can be read once per frozen model (``max_reads_per_model``), so a repeated disclosure is refused. A decision
can be closed (:func:`close_purpose`), after which the split is never read again for that purpose. Split names not
listed in the policy are refused (fail-closed) unless they appear in ``unprotected_splits``.

Limits: the log must live on persistent storage (on Kaggle a dataset version or the output of the decision session
copied back by the CLI, never only ``/kaggle/working`` of one session). Check-and-append is serialised by an
exclusive lock file ``<log>.lock`` (``O_CREAT | O_EXCL``; works on Windows and Linux, on one filesystem), so two
processes on the same machine cannot both pass the read limit; a lock older than ``LOCK_STALE_S`` is treated as
left by a killed process and removed.

Never allowed on protected splits: ``checkpoint_selection``, ``hparam_selection``, ``calibration``,
``threshold_tuning``, ``architecture_selection``, ``adaptation`` (unless the policy names a registered transductive
protocol). This is a technical guard against mistakes, not a security boundary: a person editing the policy or
the log can bypass it, which is why the policy sha256 is recorded in the protocol and every log line carries it.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from dmgcd.errors import DataIntegrityError, DataLeakError

__all__ = ["FORBIDDEN_PURPOSES", "exclusive_log", "check_events", "load_policy", "policy_sha256", "file_sha256", "authorize", "close_purpose", "read_log"]

LOCK_STALE_S = 600.0
LOCK_TIMEOUT_S = 60.0

FORBIDDEN_PURPOSES = ("checkpoint_selection", "hparam_selection", "calibration", "threshold_tuning",
                      "architecture_selection", "adaptation")


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def policy_sha256(policy: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of a policy."""
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_policy(path: Path) -> dict[str, Any]:
    """Load and validate the policy (``{"schema", "splits": {name: {...}}}``).

    Raises:
        DataIntegrityError: missing file, wrong schema or a forbidden purpose listed as allowed.
    """
    if not path.is_file():
        raise DataIntegrityError(f"access policy not found: {path}", context={"path": str(path)})
    pol = json.loads(path.read_text(encoding="utf-8"))
    if pol.get("schema") != "dmgcd.access_policy/1" or not isinstance(pol.get("splits"), dict):
        raise DataIntegrityError(f"{path}: expected schema dmgcd.access_policy/1 with a 'splits' object", context={"path": str(path)})
    for name, spec in pol["splits"].items():
        bad = [p for p in spec.get("allowed_purposes", []) if p in FORBIDDEN_PURPOSES]
        if bad:
            raise DataIntegrityError(f"policy allows forbidden purposes {bad} on protected split {name!r}", context={"split": name})
    return pol


def read_log(log_path: Path) -> list[dict[str, Any]]:
    """Entries of the JSON-lines access log (empty when the file does not exist).

    A truncated **last** line (process killed while appending) is ignored, because its request never completed; a
    malformed line anywhere else means the log was edited and raises.

    Raises:
        DataIntegrityError: a malformed line before the last one.
    """
    if not log_path.is_file():
        return []
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1:
                break
            raise DataIntegrityError(f"access log {log_path} line {i + 1} is not valid JSON", context={"path": str(log_path)}) from exc
    return out


def check_events(policy: Mapping[str, Any], events: Any, *, split: str) -> None:
    """Content check: an unprotected read or a training set must not contain events of a protected split.

    ``policy["protected_events"]`` maps protected splits to event lists; a ``null`` list means the composition is not
    frozen yet, and then every check fails closed (no event can be shown not to belong to it). Protected splits
    themselves are not checked here (their access is governed by :func:`authorize`).

    Raises:
        DataLeakError: overlap with protected events, or a pending (``null``) protected event list.
    """
    if split in policy.get("splits", {}):
        return
    evs = set(events)
    for name, lst in policy.get("protected_events", {}).items():
        if name.startswith("_"):
            continue
        if lst is None:
            raise DataLeakError(f"events of protected split {name!r} are not frozen (null in the policy); refusing {split!r} "
                                f"with events {sorted(evs)} until folds are drawn (N4) or the owner records the shared design",
                                context={"split": split, "pending": name})
        overlap = sorted(evs & set(lst))
        if overlap:
            raise DataLeakError(f"{split!r} contains events {overlap} of protected split {name!r}",
                                context={"split": split, "protected": name, "overlap": overlap})


@contextmanager
def exclusive_log(log_path: Path, *, timeout_s: float = LOCK_TIMEOUT_S, stale_s: float = LOCK_STALE_S) -> Iterator[None]:
    """Hold ``<log_path>.lock`` (created with ``O_CREAT | O_EXCL``) for the duration of the block.

    Raises:
        DataLeakError: the lock could not be taken within ``timeout_s`` (another evaluation is writing the log).
    """
    lock = Path(str(log_path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale_s:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise DataLeakError(f"access log {log_path} is locked by another process ({lock}); retry later",
                                    context={"lock": str(lock)}) from None
            time.sleep(0.1)
    try:
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        os.close(fd)
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def close_purpose(policy: Mapping[str, Any], *, split: str, purpose: str, log_path: Path, reason: str) -> dict[str, Any]:
    """Record that a decision on ``split`` for ``purpose`` is final; later :func:`authorize` calls for it are refused.

    Used after an H1/H2 decision (whatever its outcome, INCONCLUSIVE included), so that fold B cannot be re-read for
    the same hypothesis in a later campaign.
    """
    entry = {"split": split, "purpose": purpose, "event": "closed", "reason": reason, "policy_sha256": policy_sha256(policy),
             "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    with exclusive_log(log_path):
        _append(log_path, entry)
    return entry


def _append(log_path: Path, entry: Mapping[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def authorize(policy: Mapping[str, Any], *, split: str, purpose: str, phase: str, model_hash: str, log_path: Path,
              manifest_path: Path | None = None, protocol_id: str | None = None) -> dict[str, Any]:
    """Allow or refuse one evaluation request under the log lock (see :func:`_authorize_unlocked`)."""
    with exclusive_log(Path(log_path)):
        return _authorize_unlocked(policy, split=split, purpose=purpose, phase=phase, model_hash=model_hash,
                                   log_path=Path(log_path), manifest_path=manifest_path, protocol_id=protocol_id)


def _authorize_unlocked(policy: Mapping[str, Any], *, split: str, purpose: str, phase: str, model_hash: str, log_path: Path,
                        manifest_path: Path | None = None, protocol_id: str | None = None) -> dict[str, Any]:
    """Allow or refuse one evaluation request; on success append it to the access log and return the entry.

    Args:
        policy: loaded policy (:func:`load_policy`).
        split: split name, e.g. ``"fold_B"`` or ``"holdout_la2025"``; splits absent from the policy are unprotected.
        purpose: e.g. ``"final_confirmation"``, ``"h1_decision"``, ``"monitoring"`` (never a forbidden purpose).
        phase: protocol phase, e.g. ``"campaign1"``, ``"campaign2"``, ``"confirmation"``.
        model_hash: config hash + checkpoint sha256 of the frozen model.
        log_path: JSON-lines access log.
        manifest_path: manifest of the split; its sha256 must match the policy when the policy pins one.
        protocol_id: registered transductive protocol, required for ``adaptation`` when the policy allows it.

    Raises:
        DataLeakError: forbidden purpose or phase, read limit reached.
        DataIntegrityError: manifest missing or sha256 mismatch.
    """
    spec = policy["splits"].get(split)
    entry: dict[str, Any] = {"split": split, "purpose": purpose, "phase": phase, "model_hash": model_hash,
                             "policy_sha256": policy_sha256(policy),
                             "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    if spec is None:
        if split in policy.get("unprotected_splits", []):
            entry["protected"] = False
            return entry
        raise DataLeakError(f"split {split!r} is not listed in the access policy (fail-closed); listed: "
                            f"{sorted(policy['splits'])} protected, {policy.get('unprotected_splits', [])} unprotected",
                            context={"split": split})
    entry["protected"] = True
    if any(e.get("event") == "closed" and e.get("split") == split and e.get("purpose") == purpose for e in read_log(log_path)):
        raise DataLeakError(f"decision {purpose!r} on {split!r} is closed; re-reading it is not allowed",
                            context={"split": split, "purpose": purpose})
    if purpose in FORBIDDEN_PURPOSES:
        allowed_adapt = purpose == "adaptation" and protocol_id is not None and protocol_id in spec.get("transductive_protocols", [])
        if not allowed_adapt:
            raise DataLeakError(f"purpose {purpose!r} is never allowed on protected split {split!r}",
                                context={"split": split, "purpose": purpose})
    elif purpose not in spec.get("allowed_purposes", []):
        raise DataLeakError(f"purpose {purpose!r} not allowed on {split!r}; allowed {spec.get('allowed_purposes', [])}",
                            context={"split": split, "purpose": purpose})
    if phase not in spec.get("allowed_phases", []):
        raise DataLeakError(f"split {split!r} is locked in phase {phase!r}; allowed phases {spec.get('allowed_phases', [])}",
                            context={"split": split, "phase": phase})
    pinned = spec.get("manifest_sha256")
    if "manifest_sha256" in spec and not pinned:
        raise DataIntegrityError(f"split {split!r} has no frozen manifest sha256 in the policy; freeze it before any read",
                                 context={"split": split})
    if pinned:
        if manifest_path is None or not manifest_path.is_file():
            raise DataIntegrityError(f"split {split!r} requires its manifest (sha256 {pinned[:12]}...)", context={"split": split})
        got = file_sha256(manifest_path)
        if got != pinned:
            raise DataIntegrityError(f"manifest {manifest_path} sha256 {got[:12]}... != registered {pinned[:12]}...",
                                     context={"split": split, "path": str(manifest_path)})
        entry["manifest_sha256"] = got
    limit = spec.get("max_reads_per_model")
    if limit is not None:
        prior = [e for e in read_log(log_path) if e.get("split") == split and e.get("model_hash") == model_hash]
        if len(prior) >= int(limit):
            raise DataLeakError(f"split {split!r} already read {len(prior)}x for model {model_hash[:12]}...; limit {limit}",
                                context={"split": split, "model_hash": model_hash})
    if protocol_id is not None:
        entry["protocol_id"] = protocol_id
    _append(log_path, entry)
    return entry
