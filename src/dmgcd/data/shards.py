"""Uncompressed ZIP shards: atomic :class:`ShardWriter` and lazy, per-process :class:`ShardReader`.

Shards are ``ZIP_STORED`` archives (PNG/JPEG payloads are already compressed) of about
``target_bytes``. A shard is written to ``<name>.zip.tmp`` and atomically renamed when closed, so a
killed session leaves only ``.tmp`` files, which :meth:`ShardWriter.remove_stale_tmp` deletes.
Shard ids are POSIX paths relative to the tiles root, e.g. ``train/tiles_0003.zip``.
"""

from __future__ import annotations

import logging
import os
import re
import zipfile
import zlib
from pathlib import Path
from typing import Callable, Iterable, Sequence

from dmgcd.errors import DataIntegrityError
from dmgcd.io_utils import replace_with_retry

__all__ = ["ShardRecord", "ShardWriter", "ShardReader", "shard_name"]

log = logging.getLogger(__name__)

ShardRecord = tuple[str, str, int]  # (shard id, member name, size in bytes)


def shard_name(prefix: str, k: int) -> str:
    """File name of shard number ``k``: ``{prefix}_{k:04d}.zip``."""
    return f"{prefix}_{k:04d}.zip"


class ShardWriter:
    """Write members into rotating ZIP_STORED shards ``<dir>/<prefix>_<k:04d>.zip``.

    Numbering continues after the highest existing final shard in ``dir`` (safe for ``--resume``).
    A batch passed to :meth:`add_many` always lands in ONE shard (rotation happens before it when the
    current shard would exceed ``target_bytes``), so all tiles of a raw image share a shard.

    Args:
        directory: shard directory (created).
        prefix: shard file prefix.
        target_bytes: rotation threshold.
        root: root for shard ids (default: ``directory.parent``).
        on_close: callback ``(shard_id, records)`` invoked after a shard has been finalised.
        before_open: callback invoked before a new shard is opened (e.g. a free-space check).
    """

    def __init__(
        self,
        directory: Path,
        prefix: str,
        target_bytes: int,
        *,
        root: Path | None = None,
        on_close: Callable[[str, list[ShardRecord]], None] | None = None,
        before_open: Callable[[], None] | None = None,
    ) -> None:
        if target_bytes <= 0:
            raise ValueError(f"target_bytes must be > 0, got {target_bytes}")
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", prefix):
            raise ValueError(f"invalid shard prefix {prefix!r}")
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.target_bytes = int(target_bytes)
        self.root = Path(root) if root is not None else self.dir.parent
        self._on_close = on_close
        self._before_open = before_open
        self._next_k = self._first_free_index()
        self._zf: zipfile.ZipFile | None = None
        self._path: Path | None = None
        self._records: list[ShardRecord] = []
        self._bytes = 0
        self._names: set[str] = set()
        self.closed_records: list[ShardRecord] = []
        self.bytes_written = 0

    def _first_free_index(self) -> int:
        rx = re.compile(rf"^{re.escape(self.prefix)}_(\d{{4,}})\.zip$")
        ks = [int(m.group(1)) for p in self.dir.iterdir() if (m := rx.match(p.name))]
        return max(ks) + 1 if ks else 0

    def remove_stale_tmp(self) -> list[Path]:
        """Delete unfinished ``<prefix>_*.zip.tmp`` files left by a killed run; returns removed paths."""
        removed = []
        for p in self.dir.glob(f"{self.prefix}_*.zip.tmp"):
            p.unlink()
            removed.append(p)
            log.warning("removed unfinished shard %s", p)
        return removed

    def _shard_id(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _open_new(self) -> None:
        if self._before_open is not None:
            self._before_open()
        self._path = self.dir / shard_name(self.prefix, self._next_k)
        self._next_k += 1
        tmp = self._path.with_name(self._path.name + ".tmp")
        self._zf = zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
        self._records = []
        self._bytes = 0
        self._names = set()

    def _finalize(self) -> None:
        if self._zf is None or self._path is None:
            return
        tmp = Path(self._zf.filename or "")
        self._zf.close()
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        replace_with_retry(tmp, self._path)
        sid = self._shard_id(self._path)
        records = list(self._records)
        self.closed_records.extend(records)
        self._zf = None
        self._path = None
        self._records = []
        if self._on_close is not None:
            self._on_close(sid, records)

    @property
    def current_shard(self) -> str | None:
        """Id of the shard currently open (``None`` when none is open)."""
        return None if self._path is None else self._shard_id(self._path)

    def add_many(self, items: Sequence[tuple[str, bytes]]) -> list[ShardRecord]:
        """Write a batch of ``(member_name, data)`` into one shard.

        Raises:
            ValueError: duplicate member name inside the current shard or empty batch.
        """
        if not items:
            raise ValueError("add_many needs at least one item")
        size = sum(len(d) for _, d in items)
        if self._zf is not None and self._records and self._bytes + size > self.target_bytes:
            self._finalize()
        if self._zf is None:
            self._open_new()
        assert self._zf is not None and self._path is not None
        out: list[ShardRecord] = []
        sid = self._shard_id(self._path)
        for name, data in items:
            if name in self._names:
                raise ValueError(f"duplicate member {name!r} in shard {sid}")
            self._zf.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), data, zipfile.ZIP_STORED)
            self._names.add(name)
            rec = (sid, name, len(data))
            self._records.append(rec)
            out.append(rec)
        self._bytes += size
        self.bytes_written += size
        return out

    def add(self, member_name: str, data: bytes) -> ShardRecord:
        """Write one member (see :meth:`add_many`)."""
        return self.add_many([(member_name, data)])[0]

    def close(self) -> list[ShardRecord]:
        """Finalise the open shard (if any) and return all records of finalised shards."""
        self._finalize()
        return list(self.closed_records)

    def abort(self) -> None:
        """Close and DELETE the open (unfinished) shard without finalising it."""
        if self._zf is not None:
            tmp = Path(self._zf.filename or "")
            self._zf.close()
            if tmp.exists():
                tmp.unlink()
        self._zf = None
        self._path = None
        self._records = []

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *rest: object) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


class ShardReader:
    """Read members of shards under ``root``; ``ZipFile`` handles are opened lazily per process.

    The cache key contains ``os.getpid()``, so an instance inherited by a forked/spawned DataLoader
    worker never reuses the parent's file handles. Picklable (handles are not pickled).
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._handles: dict[tuple[int, str], zipfile.ZipFile] = {}

    def __getstate__(self) -> dict[str, object]:
        return {"root": self.root, "_handles": {}}

    def __setstate__(self, state: dict[str, object]) -> None:
        self.root = Path(state["root"])  # type: ignore[arg-type]
        self._handles = {}

    def _zip(self, shard: str) -> zipfile.ZipFile:
        key = (os.getpid(), shard)
        zf = self._handles.get(key)
        if zf is None:
            path = self.root / shard
            try:
                zf = zipfile.ZipFile(path, "r")
            except (zipfile.BadZipFile, OSError) as exc:
                raise DataIntegrityError(f"cannot open shard {path}: {exc}", context={"shard": str(path)}) from exc
            self._handles[key] = zf
        return zf

    def read(self, shard: str, member: str) -> bytes:
        """Return the bytes of ``member`` in ``shard`` (CRC-checked).

        Raises:
            DataIntegrityError: shard missing/corrupt, member missing or CRC mismatch.
        """
        zf = self._zip(shard)
        try:
            return zf.read(member)
        except KeyError as exc:
            raise DataIntegrityError(
                f"member {member!r} not found in shard {shard}", context={"shard": shard, "member": member}
            ) from exc
        except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as exc:
            raise DataIntegrityError(
                f"corrupt member {member!r} in shard {shard}: {exc}", context={"shard": shard, "member": member}
            ) from exc

    def members(self, shard: str) -> list[str]:
        """Member names of ``shard``."""
        return self._zip(shard).namelist()

    def verify(self, shards: Iterable[str]) -> list[str]:
        """Run ``testzip`` on each shard; returns ``"shard: member"`` strings of bad members."""
        bad = []
        for s in shards:
            first_bad = self._zip(s).testzip()
            if first_bad is not None:
                bad.append(f"{s}: {first_bad}")
        return bad

    def close_all(self) -> None:
        """Close the handles opened by THIS process."""
        pid = os.getpid()
        for key in [k for k in self._handles if k[0] == pid]:
            self._handles.pop(key).close()
