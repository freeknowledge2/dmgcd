"""Atomic Parquet / CSV / YAML writers for metadata tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from dmgcd.errors import json_sanitize
from dmgcd.io_utils import atomic_write_text, replace_with_retry, tmp_path_for

__all__ = ["atomic_write_parquet", "atomic_write_csv", "atomic_write_yaml", "read_parquet"]

log = logging.getLogger(__name__)


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to ``path`` as Parquet (pyarrow, no index) via a ``.tmp`` file + atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(path)
    try:
        df.to_parquet(tmp, index=False, engine="pyarrow")
        replace_with_retry(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def atomic_write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to ``path`` as UTF-8 CSV (``\\n`` line endings, no index) atomically."""
    return atomic_write_text(Path(path), df.to_csv(index=False, lineterminator="\n"))


def atomic_write_yaml(obj: Any, path: Path) -> Path:
    """Write ``obj`` (JSON-sanitised) as block-style YAML atomically, keeping key order."""
    text = yaml.safe_dump(json_sanitize(obj), sort_keys=False, allow_unicode=True, default_flow_style=False)
    return atomic_write_text(Path(path), text)


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file; a missing file raises ``FileNotFoundError`` naming the path."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"parquet file not found: {path}")
    return pd.read_parquet(path, engine="pyarrow")
