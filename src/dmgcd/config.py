"""Strict YAML configuration loading with ``base:`` inheritance, dataclass validation and hashing.

Inheritance rules:

* ``base: <path>`` is resolved relative to the directory of the file that declares it;
* dictionaries are merged deeply, lists and scalars from the child REPLACE the base value
  (lists are never concatenated, so e.g. ``sources`` in a child is always the complete list);
* at most :data:`MAX_BASE_DEPTH` ``base`` hops; a cycle or a missing base file raises
  :class:`ConfigMismatchError` listing the chain of files;
* the merged result never contains the ``base`` key; :func:`config_hash` is computed on it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import types
from pathlib import Path, PurePath
from typing import Any, Literal, Mapping, Sequence, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from dmgcd.errors import ConfigMismatchError, json_sanitize
from dmgcd.io_utils import atomic_write_text

__all__ = [
    "MAX_BASE_DEPTH",
    "RESOLVED_CONFIG_NAME",
    "load_yaml_file",
    "load_config_dict",
    "deep_merge",
    "dataclass_from_dict",
    "load_yaml_config",
    "config_hash",
    "save_resolved_config",
]

T = TypeVar("T")
MAX_BASE_DEPTH = 3
RESOLVED_CONFIG_NAME = "config_resolved.yaml"
_NONE_TYPE = type(None)


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys."""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in out:
            mark = key_node.start_mark
            raise ConfigMismatchError(
                f"duplicate key {key!r} in {mark.name} line {mark.line + 1}",
                context={"key": str(key), "file": str(mark.name), "line": mark.line + 1},
            )
        out[key] = loader.construct_object(value_node, deep=deep)
    return out


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load one YAML file (no inheritance) that must contain a mapping at top level.

    Raises:
        ConfigMismatchError: file missing, YAML syntax error, duplicate key or non-mapping root.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigMismatchError(f"config file not found: {path}", context={"path": str(path)})
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.load(fh, Loader=_StrictLoader)  # noqa: S506 - _StrictLoader derives from SafeLoader
    except yaml.YAMLError as exc:
        raise ConfigMismatchError(f"YAML syntax error in {path}: {exc}", context={"path": str(path)}) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigMismatchError(
            f"config root of {path} must be a mapping, got {type(data).__name__}",
            context={"path": str(path)},
        )
    return data


def deep_merge(base: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` deep-merged with ``child`` (child wins; dicts merge, lists/scalars replace).

    Neither input is modified.
    """
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in child.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _chain_str(chain: Sequence[Path]) -> str:
    return " -> ".join(str(p) for p in chain)


def _load_chain(path: Path, chain: list[Path]) -> dict[str, Any]:
    resolved = Path(path).resolve()
    if resolved in chain:
        full = [*chain, resolved]
        raise ConfigMismatchError(
            f"config inheritance cycle: {_chain_str(full)}", context={"chain": [str(p) for p in full]}
        )
    if len(chain) > MAX_BASE_DEPTH:
        full = [*chain, resolved]
        raise ConfigMismatchError(
            f"config inheritance deeper than {MAX_BASE_DEPTH} base levels: {_chain_str(full)}",
            context={"chain": [str(p) for p in full]},
        )
    if not resolved.is_file():
        full = [*chain, resolved]
        raise ConfigMismatchError(
            f"config file not found: {resolved} (chain: {_chain_str(full)})",
            context={"chain": [str(p) for p in full], "missing": str(resolved)},
        )
    data = load_yaml_file(resolved)
    base = data.pop("base", None)
    if base is None:
        return data
    if not isinstance(base, str) or not base.strip():
        raise ConfigMismatchError(
            f"'base' in {resolved} must be a non-empty path string, got {base!r}", context={"path": str(resolved)}
        )
    parent = _load_chain(resolved.parent / base, [*chain, resolved])
    return deep_merge(parent, data)


def load_config_dict(path: Path) -> dict[str, Any]:
    """Load ``path`` and resolve its ``base:`` chain into one merged dictionary (without ``base``).

    Raises:
        ConfigMismatchError: missing file, cycle, depth > MAX_BASE_DEPTH, YAML error, duplicate key.
    """
    return _load_chain(Path(path), [])


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _mismatch(where: str, tp: Any, value: Any) -> ConfigMismatchError:
    return ConfigMismatchError(
        f"config key '{where}': expected {_type_name(tp)}, got {type(value).__name__} ({value!r})",
        context={"key": where, "expected": _type_name(tp), "got": type(value).__name__},
    )


def _coerce(value: Any, tp: Any, where: str) -> Any:
    if tp is Any:
        return value
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is Union or (hasattr(types, "UnionType") and origin is getattr(types, "UnionType")):
        if value is None:
            if _NONE_TYPE in args:
                return None
            raise _mismatch(where, tp, value)
        for arg in args:
            if arg is _NONE_TYPE:
                continue
            try:
                return _coerce(value, arg, where)
            except ConfigMismatchError:
                continue
        raise _mismatch(where, tp, value)
    if origin is Literal:
        for allowed in args:
            if value == allowed and type(value) is type(allowed):
                return value
        raise ConfigMismatchError(
            f"config key '{where}': expected one of {list(args)}, got {value!r}",
            context={"key": where, "expected": list(args), "got": value},
        )
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(value, Mapping):
            raise _mismatch(where, tp, value)
        return _build(tp, value, where)
    if origin in (list, Sequence) or tp in (list,):
        if not isinstance(value, list):
            raise _mismatch(where, tp, value)
        if not args:
            return list(value)
        return [_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is tuple or tp is tuple:
        if not isinstance(value, (list, tuple)):
            raise _mismatch(where, tp, value)
        if not args:
            return tuple(value)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{where}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise ConfigMismatchError(
                f"config key '{where}': expected {len(args)} items, got {len(value)}",
                context={"key": where, "expected_len": len(args), "got_len": len(value)},
            )
        return tuple(_coerce(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
    if origin in (dict, Mapping) or tp is dict:
        if not isinstance(value, Mapping):
            raise _mismatch(where, tp, value)
        if not args:
            return dict(value)
        kt, vt = args
        return {_coerce(k, kt, f"{where}.<key>"): _coerce(v, vt, f"{where}.{k}") for k, v in value.items()}
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise _mismatch(where, tp, value)
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise _mismatch(where, tp, value)
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise _mismatch(where, tp, value)
    if tp is str:
        if isinstance(value, str):
            return value
        raise _mismatch(where, tp, value)
    if isinstance(tp, type) and issubclass(tp, PurePath):
        if isinstance(value, (str, PurePath)):
            return tp(value)
        raise _mismatch(where, tp, value)
    if isinstance(tp, type):
        if isinstance(value, tp):
            return value
        raise _mismatch(where, tp, value)
    raise ConfigMismatchError(
        f"config key '{where}': unsupported annotation {tp!r} in dataclass schema", context={"key": where}
    )


def _build(cls: type[T], data: Mapping[str, Any], prefix: str) -> T:
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}  # type: ignore[arg-type]
    for key in data:
        if key not in fields:
            where = f"{prefix}.{key}" if prefix else str(key)
            raise ConfigMismatchError(
                f"unknown config key '{where}' (allowed: {sorted(fields)})",
                context={"key": where, "allowed": sorted(fields)},
            )
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        where = f"{prefix}.{name}" if prefix else name
        if name in data:
            kwargs[name] = _coerce(data[name], hints[name], where)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
            raise ConfigMismatchError(
                f"missing required config key '{where}' (type {_type_name(hints[name])})",
                context={"key": where, "expected": _type_name(hints[name])},
            )
    return cls(**kwargs)


def dataclass_from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build dataclass ``cls`` from ``data`` with strict key and type validation.

    Supported annotations: bool, int, float (accepts int), str, Path, Literal, Optional/Union,
    list[T], tuple[...], dict[K, V], nested dataclasses, Any.

    Raises:
        ConfigMismatchError: unknown key (message names the dotted key), missing required key or a
            value of the wrong type (message names the expected type).
    """
    if not (dataclasses.is_dataclass(cls) and isinstance(cls, type)):
        raise TypeError(f"dataclass_from_dict expects a dataclass type, got {cls!r}")
    return _build(cls, data, "")


def save_resolved_config(cfg: Mapping[str, Any], run_dir: Path) -> Path:
    """Write the merged config to ``run_dir/config_resolved.yaml`` atomically and return the path."""
    text = yaml.safe_dump(json_sanitize(dict(cfg)), sort_keys=False, allow_unicode=True)
    return atomic_write_text(Path(run_dir) / RESOLVED_CONFIG_NAME, text)


def load_yaml_config(path: Path, cls: type[T], *, run_dir: Path | None = None) -> T:
    """Load a YAML config (with ``base:`` inheritance) into dataclass ``cls`` with strict validation.

    Args:
        path: YAML file.
        cls: dataclass type describing the schema.
        run_dir: when given, the merged config is written to ``run_dir/config_resolved.yaml``.

    Returns:
        Instance of ``cls``.

    Raises:
        ConfigMismatchError: see :func:`load_config_dict` and :func:`dataclass_from_dict`.
    """
    merged = load_config_dict(Path(path))
    obj = dataclass_from_dict(cls, merged)
    if run_dir is not None:
        save_resolved_config(merged, Path(run_dir))
    return obj


def _drop_path(d: dict[str, Any], dotted: str) -> None:
    parts = dotted.split(".")
    cur: Any = d
    for part in parts[:-1]:
        if not isinstance(cur, dict) or part not in cur:
            return
        cur = cur[part]
    if isinstance(cur, dict):
        cur.pop(parts[-1], None)


def config_hash(cfg: Mapping[str, Any] | Any, exclude: set[str] | frozenset[str] = frozenset()) -> str:
    """Return the SHA-256 of the canonical JSON of ``cfg`` without the ``exclude`` keys.

    Canonical JSON: ``sort_keys=True``, ``separators=(",", ":")``, ``ensure_ascii=False``; Paths become
    POSIX strings. ``exclude`` holds dotted paths from the root (``"logging.level"`` removes the nested
    key ``level`` of ``logging``). The top-level ``base`` key is always ignored. A dataclass instance
    is accepted and converted with ``dataclasses.asdict``.

    Returns:
        64-character hex digest.
    """
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        data: dict[str, Any] = dataclasses.asdict(cfg)
    elif isinstance(cfg, Mapping):
        data = copy.deepcopy(dict(cfg))
    else:
        raise TypeError(f"config_hash expects a mapping or dataclass instance, got {type(cfg).__name__}")
    data.pop("base", None)
    for dotted in exclude:
        _drop_path(data, dotted)
    canonical = json.dumps(json_sanitize(data), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
