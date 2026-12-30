"""Read BRIGHT files from the official layout or from per-folder ZIP packs, with identical bytes.

A prepared data root holds the three layout folders ``pre-event/``, ``post-event/``, ``target/`` with the original
GeoTIFFs, or, where disk is short (Kaggle, 20 GB working directory; R-core is 17.8 GB unpacked), the same files as
members of ``pre-event.zip``, ``post-event.zip`` and ``target.zip`` next to the manifest (deflate, lossless: member
bytes are the original file bytes). Paths stay ``<folder>/<file>`` in both layouts, so the manifest, its sha256, the
dataset lock and every consumer are identical. A loose file wins over a pack member of the same path.

ZIP handles are opened lazily and cached per process (``os.getpid``), so a ``Dataset`` holding only the root stays
picklable and every DataLoader worker (spawn on Windows, fork on Linux) opens its own handle.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

from dmgcd.errors import DataIntegrityError

__all__ = ["LAYOUT_DIRS", "pack_path", "is_packed", "exists", "read_bytes", "sha256", "list_files"]

LAYOUT_DIRS = ("pre-event", "post-event", "target")
_HANDLES: dict[tuple[int, str], zipfile.ZipFile] = {}


def pack_path(root: Path, folder: str) -> Path:
    """``<root>/<folder>.zip``."""
    return Path(root) / f"{folder}.zip"


def is_packed(root: Path) -> bool:
    """True when any layout folder of ``root`` is stored as a ZIP pack."""
    return any(pack_path(root, d).is_file() for d in LAYOUT_DIRS)


def _split(rel: str) -> tuple[str, str]:
    folder, _, name = rel.replace("\\", "/").partition("/")
    if folder not in LAYOUT_DIRS or not name or "/" in name:
        raise DataIntegrityError(f"{rel!r} is not '<layout folder>/<file>' with folder in {LAYOUT_DIRS}", context={"path": rel})
    return folder, name


def _zip(path: Path) -> zipfile.ZipFile:
    key = (os.getpid(), str(path))
    zf = _HANDLES.get(key)
    if zf is None:
        zf = _HANDLES[key] = zipfile.ZipFile(path, "r")
    return zf


def exists(root: Path, rel: str) -> bool:
    """True when ``<root>/<rel>`` is a loose file or a member of its folder's pack."""
    folder, name = _split(rel)
    if (Path(root) / folder / name).is_file():
        return True
    z = pack_path(root, folder)
    if not z.is_file():
        return False
    try:
        _zip(z).getinfo(name)
        return True
    except KeyError:
        return False


def read_bytes(root: Path, rel: str) -> bytes:
    """Bytes of ``<root>/<rel>``, from the loose file or from the folder's pack (CRC checked by zipfile).

    Raises:
        DataIntegrityError: neither the file nor a pack member exists.
    """
    folder, name = _split(rel)
    p = Path(root) / folder / name
    if p.is_file():
        return p.read_bytes()
    z = pack_path(root, folder)
    if z.is_file():
        try:
            return _zip(z).read(name)
        except KeyError:
            pass
    raise DataIntegrityError(f"missing BRIGHT file {p} (no loose file, and not a member of {z})", context={"path": str(p)})


def sha256(root: Path, rel: str) -> str:
    """sha256 of the bytes :func:`read_bytes` returns."""
    return hashlib.sha256(read_bytes(root, rel)).hexdigest()


def list_files(root: Path, folder: str) -> list[tuple[str, int]]:
    """``(file name, size in bytes)`` of every ``*.tif`` of ``folder``: loose files and pack members, sorted by name.

    Raises:
        DataIntegrityError: the same name exists as a loose file and as a pack member with different sizes.
    """
    out: dict[str, int] = {}
    d = Path(root) / folder
    if d.is_dir():
        out.update({f.name: f.stat().st_size for f in d.glob("*.tif")})
    z = pack_path(root, folder)
    if z.is_file():
        for info in _zip(z).infolist():
            if info.filename.endswith(".tif") and "/" not in info.filename:
                if info.filename in out and out[info.filename] != info.file_size:
                    raise DataIntegrityError(f"{folder}/{info.filename}: loose file and pack member differ in size", context={})
                out.setdefault(info.filename, info.file_size)
    return sorted(out.items())
