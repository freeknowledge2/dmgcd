"""Atomic, Windows-robust file writes and hashing.

Every writer stages data in ``<name>.tmp`` in the target directory, flushes + fsyncs it and then
``os.replace``-s it onto the target. On Windows ``os.replace`` fails with ``PermissionError`` while an
antivirus / indexer / another reader holds the file; we retry 5 times with a 0.2 s linear backoff.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from dmgcd.errors import json_sanitize
from dmgcd.platform_utils import is_windows

__all__ = [
    "LARGE_WRITE_BYTES",
    "atomic_write_bytes",
    "atomic_write_text",
    "atomic_write_json",
    "atomic_torch_save",
    "replace_with_retry",
    "sha256_file",
    "sha256_bytes",
    "tmp_path_for",
]

log = logging.getLogger(__name__)

LARGE_WRITE_BYTES = 100 * 1024**2
_RETRIES = 5
_BACKOFF_S = 0.2
_T = TypeVar("_T")


def tmp_path_for(path: Path) -> Path:
    """Return the staging path used for atomic writes of ``path`` (``<name>.tmp`` next to it)."""
    return path.with_suffix(path.suffix + ".tmp")


def _retry_windows(op: Callable[[], _T], what: str, path: Path) -> _T:
    attempts = _RETRIES if is_windows() else 1
    last: PermissionError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return op()
        except PermissionError as exc:
            last = exc
            if attempt == attempts:
                break
            delay = _BACKOFF_S * attempt
            log.warning("%s %s: PermissionError (attempt %d/%d), retry in %.1fs", what, path, attempt, attempts, delay)
            time.sleep(delay)
    assert last is not None
    raise PermissionError(
        f"{what} {path} failed after {attempts} attempt(s): {last}"
    ) from last


def replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace(src, dst)`` with 5 retries on ``PermissionError`` on Windows.

    Raises:
        PermissionError: when the file is still locked after all retries.
        OSError: any other failure of ``os.replace``.
    """
    _retry_windows(lambda: os.replace(src, dst), "os.replace ->", dst)


def _check_space(path: Path, nbytes: int) -> None:
    if nbytes > LARGE_WRITE_BYTES:
        from dmgcd.disk import require_free_gb

        require_free_gb(path.parent, nbytes / 1024**3)


def _write_staged(path: Path, writer: Callable[[Any], None]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(path)
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        replace_with_retry(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                log.warning("cannot remove staging file %s: %s", tmp, exc)
        raise
    return path


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write ``data`` to ``path`` (creates parent directories).

    Args:
        path: destination file.
        data: bytes to write.

    Returns:
        ``path`` as :class:`Path`.

    Raises:
        DiskBudgetError: payload > 100 MB and not enough free space.
        OSError / PermissionError: write or replace failed (staging file is removed).
    """
    path = Path(path)
    _check_space(path, len(data))
    return _write_staged(path, lambda fh: fh.write(data))


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write ``text`` encoded with ``encoding``; newlines are written verbatim (no CRLF).

    Raises:
        Same as :func:`atomic_write_bytes`.
    """
    return atomic_write_bytes(Path(path), text.encode(encoding))


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2, sanitize: bool = True) -> Path:
    """Atomically write ``obj`` as UTF-8 JSON (strict: no NaN/Infinity).

    Args:
        path: destination file.
        obj: JSON-like structure.
        indent: indentation passed to ``json.dumps``.
        sanitize: convert Paths/numpy/NaN via :func:`dmgcd.errors.json_sanitize` before dumping.

    Raises:
        TypeError / ValueError: object not serialisable (only when ``sanitize=False``).
        OSError: write failed.
    """
    payload = json_sanitize(obj) if sanitize else obj
    text = json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False, sort_keys=False)
    return atomic_write_text(Path(path), text + "\n")


def _estimate_nbytes(obj: Any, _depth: int = 0) -> int:
    if _depth > 50:
        return 0
    nbytes = 0
    numel = getattr(obj, "numel", None)
    elsize = getattr(obj, "element_size", None)
    if callable(numel) and callable(elsize):
        return int(numel()) * int(elsize())
    if isinstance(obj, dict):
        for v in obj.values():
            nbytes += _estimate_nbytes(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nbytes += _estimate_nbytes(v, _depth + 1)
    elif isinstance(obj, (bytes, bytearray)):
        nbytes += len(obj)
    return nbytes


def atomic_torch_save(obj: Any, path: Path) -> Path:
    """Atomically ``torch.save`` ``obj`` to ``path``.

    Writes ``path.with_suffix(path.suffix + ".tmp")``, fsyncs, ``os.replace``-s with Windows retry and
    finally verifies that ``path`` exists. When the tensors inside ``obj`` exceed 100 MB the free space
    is checked first (estimate = sum of tensor ``numel*element_size`` + 10 %).

    Args:
        obj: any object accepted by ``torch.save`` (typically a checkpoint dict).
        path: destination file.

    Returns:
        ``path`` as :class:`Path`.

    Raises:
        DiskBudgetError: not enough free disk space for a large checkpoint.
        OSError: write/replace failed or ``path`` missing after replace.
    """
    import torch  # lazy: torch is optional for CPU-only tooling

    path = Path(path)
    _check_space(path, int(_estimate_nbytes(obj) * 1.1))
    _write_staged(path, lambda fh: torch.save(obj, fh))
    if not path.exists():
        raise OSError(f"atomic_torch_save: {path} does not exist after os.replace")
    return path


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the hex SHA-256 digest of the file at ``path`` (streamed in ``chunk_size`` blocks).

    Raises:
        FileNotFoundError: ``path`` does not exist.
        OSError: read error.
    """
    h = hashlib.sha256()
    with open(Path(path), "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def iter_lines_utf8(path: Path) -> Iterable[str]:
    """Yield lines (without trailing newline) of a UTF-8 text file.

    Raises:
        FileNotFoundError / UnicodeDecodeError: as raised by ``open``/decoding.
    """
    with open(Path(path), "r", encoding="utf-8", newline="") as fh:
        for line in fh:
            yield line.rstrip("\r\n")
