"""Platform detection (Windows / Kaggle), effective CPU count, signal-safe shutdown hooks, repo root."""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from pathlib import Path
from types import FrameType
from typing import Any, Callable

__all__ = [
    "is_windows",
    "is_kaggle",
    "platform_name",
    "cpu_count_effective",
    "register_shutdown_handlers",
    "shutdown_requested",
    "project_root",
    "KAGGLE_WORKING",
    "KAGGLE_INPUT",
]

log = logging.getLogger(__name__)

KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")

_lock = threading.Lock()
_callbacks: list[Callable[[], None]] = []
_called: set[int] = set()
_installed: dict[int, Any] = {}
_shutdown_event = threading.Event()


def is_windows() -> bool:
    """Return ``True`` when running on Windows (``os.name == "nt"``)."""
    return os.name == "nt"


def is_kaggle() -> bool:
    """Return ``True`` inside a Kaggle kernel.

    Detection: env ``KAGGLE_KERNEL_RUN_TYPE`` is set, or ``/kaggle/working`` exists (never checked on
    Windows, where that path would resolve to the current drive).
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True
    return (not is_windows()) and KAGGLE_WORKING.is_dir()


def platform_name() -> str:
    """Return ``"kaggle"``, ``"windows"``, ``"linux"`` or ``sys.platform`` for other systems."""
    if is_kaggle():
        return "kaggle"
    if is_windows():
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def cpu_count_effective() -> int:
    """Return the number of CPUs usable by this process.

    Uses ``len(os.sched_getaffinity(0))`` when the platform provides it (Linux, respects cgroups
    affinity), otherwise ``os.cpu_count()``; never returns less than 1.
    """
    getaff = getattr(os, "sched_getaffinity", None)
    if getaff is not None:
        try:
            return max(1, len(getaff(0)))
        except OSError as exc:
            log.warning("os.sched_getaffinity(0) failed (%s); falling back to os.cpu_count()", exc)
    return max(1, os.cpu_count() or 1)


def _shutdown_signals() -> list[int]:
    sigs = [signal.SIGINT]
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            sigs.append(getattr(signal, name))
    return sigs


def _dispatch(signum: int, frame: FrameType | None) -> None:
    first = not _shutdown_event.is_set()
    _shutdown_event.set()
    with _lock:
        pending = [cb for cb in _callbacks if id(cb) not in _called]
        for cb in pending:
            _called.add(id(cb))
    if first:
        log.warning("received signal %s: requesting graceful shutdown", signal.Signals(signum).name)
    for cb in pending:
        try:
            cb()
        except Exception:  # noqa: BLE001 - a failing hook must not prevent the other hooks
            log.exception("shutdown callback %r failed", cb)
    if not first:
        log.warning("second signal %s: aborting", signal.Signals(signum).name)
        raise KeyboardInterrupt


def register_shutdown_handlers(callback: Callable[[], None]) -> list[str]:
    """Register ``callback`` to run once on SIGINT / SIGTERM / SIGBREAK (whichever exist).

    Semantics: signal handlers are installed once per process (idempotent); registering the same
    callback object again is a no-op. On the first signal every registered callback is called exactly
    once and :func:`shutdown_requested` becomes ``True``; the process keeps running so the caller can
    checkpoint and exit. A second signal raises ``KeyboardInterrupt`` in the main thread.

    Args:
        callback: zero-argument callable; exceptions inside it are logged, not propagated.

    Returns:
        Names of the signals handled, e.g. ``["SIGINT", "SIGTERM"]``.

    Raises:
        ValueError: when called outside the main thread (``signal.signal`` restriction).
    """
    with _lock:
        if all(cb is not callback for cb in _callbacks):
            _callbacks.append(callback)
        for sig in _shutdown_signals():
            if sig not in _installed:
                _installed[sig] = signal.signal(sig, _dispatch)
        return [signal.Signals(s).name for s in _installed]


def shutdown_requested() -> bool:
    """Return ``True`` once a shutdown signal has been received."""
    return _shutdown_event.is_set()


def _reset_shutdown_handlers() -> None:
    """Restore previous signal handlers and clear registered callbacks (used by tests)."""
    with _lock:
        for sig, prev in _installed.items():
            signal.signal(sig, prev if prev is not None else signal.SIG_DFL)
        _installed.clear()
        _callbacks.clear()
        _called.clear()
        _shutdown_event.clear()


def project_root() -> Path:
    """Return the dmgcd repository root (directory holding ``pyproject.toml`` and ``configs/``).

    Resolution order: env ``DMGCD_ROOT``; the current directory or a parent containing
    ``configs/`` and a ``pyproject.toml`` naming ``dmgcd``; the source checkout of this package
    (editable install: ``src/dmgcd/../..``); finally the current working directory.
    """
    env = os.environ.get("DMGCD_ROOT")
    if env:
        return Path(env).resolve()

    def _is_root(p: Path) -> bool:
        pp = p / "pyproject.toml"
        if not (pp.is_file() and (p / "configs").is_dir()):
            return False
        try:
            return 'name = "dmgcd"' in pp.read_text(encoding="utf-8")
        except OSError:
            return False

    cwd = Path.cwd().resolve()
    for cand in (cwd, *cwd.parents):
        if _is_root(cand):
            return cand
    pkg_root = Path(__file__).resolve().parents[2]
    if _is_root(pkg_root):
        return pkg_root
    return cwd
