"""Logging setup and an append-only JSONL metrics writer that tolerates killed sessions."""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import sys
from pathlib import Path
from types import TracebackType
from typing import Any, Iterator

from dmgcd.errors import json_sanitize

__all__ = ["setup_logging", "JsonlWriter", "read_jsonl", "LOG_FORMAT"]

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_HANDLER_TAG = "_dmgcd_handler"
log = logging.getLogger(__name__)


def setup_logging(run_dir: Path | None = None, level: str | int = "INFO") -> logging.Logger:
    """Configure the root logger: stderr handler plus ``run_dir/log.txt`` (UTF-8, append) if given.

    Idempotent: handlers previously installed by this function are replaced, foreign handlers kept.

    Args:
        run_dir: directory for ``log.txt`` (created when missing) or ``None`` for console only.
        level: logging level name or number.

    Returns:
        The root logger.

    Raises:
        ValueError: unknown level name.
    """
    lvl = logging.getLevelName(level.upper()) if isinstance(level, str) else int(level)
    if not isinstance(lvl, int):
        raise ValueError(f"unknown logging level {level!r}")
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, _HANDLER_TAG, False):
            root.removeHandler(h)
            h.close()
    fmt = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    setattr(console, _HANDLER_TAG, True)
    root.addHandler(console)
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(run_dir / "log.txt", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        setattr(fh, _HANDLER_TAG, True)
        root.addHandler(fh)
    root.setLevel(lvl)
    return root


class JsonlWriter:
    """Append JSON records (one per line) to a file; flush + fsync every ``fsync_every`` records.

    Each record gets a ``ts`` field (ISO-8601, local tz) unless it already has one. Use as a context
    manager or call :meth:`close`.

    Args:
        path: target ``.jsonl`` file (parent created).
        fsync_every: number of writes between ``os.fsync`` calls (1 = every record).
    """

    def __init__(self, path: Path, fsync_every: int = 1) -> None:
        if fsync_every < 1:
            raise ValueError(f"fsync_every must be >= 1, got {fsync_every}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        self._fsync_every = fsync_every
        self._count = 0

    def write(self, record: dict[str, Any]) -> None:
        """Append one record. Raises ``ValueError`` when the writer is closed."""
        if self._fh.closed:
            raise ValueError(f"JsonlWriter for {self.path} is closed")
        rec = dict(record)
        rec.setdefault("ts", _dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        self._fh.write(json.dumps(json_sanitize(rec), ensure_ascii=False, allow_nan=False) + "\n")
        self._count += 1
        self._fh.flush()
        if self._count % self._fsync_every == 0:
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        """Flush, fsync and close the file (idempotent)."""
        if not self._fh.closed:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records of a JSONL file; a truncated LAST line (killed session) is skipped with a warning.

    Raises:
        ValueError: a corrupt line that is not the last one (context: path and line number).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            if i == len(lines) and not line.endswith("\n"):
                log.warning("skipping truncated last line %d of %s", i, path)
                return
            raise ValueError(f"corrupt JSONL line {i} in {path}: {exc}") from exc
