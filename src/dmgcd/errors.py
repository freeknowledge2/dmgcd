"""Exception hierarchy, process exit codes and the ``cli_entry`` decorator.

Exit codes (contract, see AGENTS.md):

==== ==========================================================================
0    OK (also status ``time_budget_reached`` and a gate result ``FAIL``)
1    unexpected exception (also argparse usage errors)
2    EnvironmentPreconditionError (no GPU when required, bad precision lock, wrong platform)
3    DataIntegrityError / DataLeakError
4    LicenseTrackError
5    DiskBudgetError
6    ResumeError / ConfigMismatchError
7    TrainingDivergedError
8    QualityGateError
9    RemoteIOError
130  KeyboardInterrupt
==== ==========================================================================
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import logging
import math
import os
import platform
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "DmgcdError",
    "EnvironmentPreconditionError",
    "ModelUnavailableError",
    "DataIntegrityError",
    "DataLeakError",
    "LicenseTrackError",
    "DiskBudgetError",
    "ResumeError",
    "ConfigMismatchError",
    "TrainingDivergedError",
    "QualityGateError",
    "RemoteIOError",
    "CliResult",
    "cli_entry",
    "EXIT_OK",
    "EXIT_UNEXPECTED",
    "EXIT_INTERRUPTED",
    "json_sanitize",
]

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_INTERRUPTED = 130


class DmgcdError(Exception):
    """Base class of all expected dmgcd failures.

    Args:
        message: human readable description; should contain the path/value/expectation involved.
        context: optional structured details, serialised into ``report.json`` under ``context``.
        status: report status string written by ``cli_entry`` (default ``"ERROR"``), e.g. ``"MISMATCH"``.

    Attributes:
        exit_code: process exit code used by :func:`cli_entry`.
    """

    exit_code: int = EXIT_UNEXPECTED

    def __init__(
        self,
        message: str,
        *,
        context: Mapping[str, Any] | None = None,
        status: str = "ERROR",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context or {})
        self.status = status


class EnvironmentPreconditionError(DmgcdError):
    """Platform/hardware/precision-lock precondition not met (exit 2)."""

    exit_code = 2


class ModelUnavailableError(EnvironmentPreconditionError):
    """An optional model (ChangeMamba) cannot be built in this environment: missing third-party code,
    unpinned commit or a failed kernel gate (exit 2)."""

    exit_code = 2


class DataIntegrityError(DmgcdError):
    """Data does not match its expected structure or content (exit 3)."""

    exit_code = 3


class DataLeakError(DmgcdError):
    """Evaluation data leaked into training or checkpoint selection (exit 3)."""

    exit_code = 3


class LicenseTrackError(DmgcdError):
    """Requested sources are not allowed on the requested license track (exit 4)."""

    exit_code = 4


class DiskBudgetError(DmgcdError):
    """Not enough free disk space or the data budget would be exceeded (exit 5)."""

    exit_code = 5


class ResumeError(DmgcdError):
    """A run cannot be resumed from its checkpoint state (exit 6)."""

    exit_code = 6


class ConfigMismatchError(DmgcdError):
    """Configuration invalid (unknown key, wrong type, cycle) or inconsistent with a run (exit 6)."""

    exit_code = 6


class TrainingDivergedError(DmgcdError):
    """Training produced non-finite losses or otherwise diverged (exit 7)."""

    exit_code = 7


class QualityGateError(DmgcdError):
    """A mandatory quality gate rejected the result (exit 8)."""

    exit_code = 8


class RemoteIOError(DmgcdError):
    """Remote I/O (HTTP, Hub) failed after retries or the server violates the protocol (exit 9)."""

    exit_code = 9


@dataclass
class CliResult:
    """Return value of a CLI ``main`` wrapped with :func:`cli_entry`.

    Attributes:
        status: report status, e.g. ``"OK"``, ``"PASS"``, ``"FAIL"``, ``"SKIPPED_PLATFORM"``.
        exit_code: process exit code (``0`` unless the command decides otherwise).
        details: JSON-serialisable payload stored under ``details`` in ``report.json``.
        summary: optional lines printed to stdout as the final CLI summary.
    """

    status: str = "OK"
    exit_code: int = EXIT_OK
    details: dict[str, Any] = field(default_factory=dict)
    summary: list[str] = field(default_factory=list)


def json_sanitize(obj: Any) -> Any:
    """Convert ``obj`` into strictly JSON-serialisable data.

    Paths become strings, tuples/sets become lists, numpy scalars/arrays become Python values,
    non-finite floats become ``None`` and unknown objects become ``repr(obj)``.

    Args:
        obj: arbitrary nested structure.

    Returns:
        A structure accepted by ``json.dumps(..., allow_nan=False)``.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        return [json_sanitize(v) for v in items]
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    item = getattr(obj, "item", None)
    tolist = getattr(obj, "tolist", None)
    if callable(tolist) and type(obj).__module__.startswith("numpy"):
        return json_sanitize(tolist())
    if callable(item) and type(obj).__module__.startswith(("numpy", "torch")):
        try:
            return json_sanitize(item())
        except (TypeError, ValueError, RuntimeError):
            return repr(obj)
    return repr(obj)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _platform_info() -> dict[str, Any]:
    from dmgcd.platform_utils import is_kaggle, platform_name

    return {
        "name": platform_name(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "kaggle": is_kaggle(),
    }


def _extract_arg(argv: Sequence[str], name: str) -> str | None:
    flag = f"--{name}"
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _write_report(report_dir: Path, names: Sequence[str], report: dict[str, Any]) -> None:
    # Local import: io_utils imports this module (for exceptions), avoid an import cycle at load time.
    from dmgcd.io_utils import atomic_write_json

    for name in names:
        atomic_write_json(report_dir / name, report)


def cli_entry(
    report_dir_arg: str | Sequence[str] = "out",
    *,
    default_report_dir: str = "reports",
    command: str | None = None,
) -> Callable[[Callable[..., CliResult | int | None]], Callable[..., int]]:
    """Decorate a CLI ``main(argv)`` so that exceptions map to exit codes and a report is written.

    The wrapped function receives ``argv`` (``list[str]``, defaults to ``sys.argv[1:]``) and returns a
    :class:`CliResult`, an ``int`` exit code or ``None`` (== OK). The report directory is taken from
    ``--<report_dir_arg>`` in argv (falls back to ``default_report_dir``). The report is written to
    ``<dir>/report.json`` and to ``<dir>/report_<command>.json`` so that successive CLIs sharing one
    directory do not lose each other's results. Under ``torchrun`` only ``RANK == 0`` writes.

    Report schema: ``{command, status, exit_code, error_type, message, started, finished, argv,
    platform, details, context, traceback}``.

    Mapping: ``DmgcdError`` -> ``exc.exit_code``; ``KeyboardInterrupt`` -> 130; argparse usage error
    (``SystemExit`` != 0) -> 1; any other ``Exception`` -> 1. ``SystemExit(0)`` (``--help``) returns 0
    without writing a report. If the report itself cannot be written, the exit code becomes 1 when it
    would otherwise have been 0.

    Args:
        report_dir_arg: name of the CLI option (without ``--``) holding the report directory, or a
            sequence of names tried in order (first present wins), e.g. ``("out", "tiles")``.
        default_report_dir: directory used when none of the options is present.
        command: name used in the report; defaults to the wrapped function's module name.

    Returns:
        Decorator producing ``main(argv: list[str] | None = None) -> int``.
    """

    def decorator(func: Callable[..., CliResult | int | None]) -> Callable[..., int]:
        cmd = command or func.__module__.rsplit(".", 1)[-1]
        if cmd == "__main__":
            main_mod = sys.modules.get("__main__")
            spec = getattr(main_mod, "__spec__", None)
            cmd = (spec.name.rsplit(".", 1)[-1] if spec is not None and spec.name else "main")

        @functools.wraps(func)
        def wrapper(argv: list[str] | None = None) -> int:
            args = list(sys.argv[1:] if argv is None else argv)
            started = _now_iso()
            report: dict[str, Any] = {
                "command": cmd,
                "status": "OK",
                "exit_code": EXIT_OK,
                "error_type": None,
                "message": None,
                "started": started,
                "finished": None,
                "argv": args,
                "platform": _platform_info(),
                "details": {},
                "context": {},
                "traceback": None,
            }
            summary: list[str] = []
            try:
                result = func(args)
                if isinstance(result, CliResult):
                    report.update(status=result.status, exit_code=int(result.exit_code))
                    report["details"] = result.details
                    summary = list(result.summary)
                elif isinstance(result, int) and not isinstance(result, bool):
                    report.update(exit_code=result, status="OK" if result == 0 else "ERROR")
                elif result is not None:
                    raise TypeError(
                        f"{cmd}: main() must return CliResult, int or None, got {type(result).__name__}"
                    )
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                if code == 0:
                    return 0
                report.update(
                    status="ERROR",
                    exit_code=EXIT_UNEXPECTED,
                    error_type="ArgumentError",
                    message=f"argument parsing failed (argparse exit code {code})",
                )
            except KeyboardInterrupt:
                log.warning("%s: interrupted by user (KeyboardInterrupt)", cmd)
                report.update(
                    status="INTERRUPTED",
                    exit_code=EXIT_INTERRUPTED,
                    error_type="KeyboardInterrupt",
                    message="interrupted",
                )
            except DmgcdError as exc:
                tb = traceback.format_exc()
                log.error("%s failed [%s, exit %d]: %s\n%s", cmd, type(exc).__name__, exc.exit_code, exc.message, tb)
                report.update(
                    status=exc.status,
                    exit_code=exc.exit_code,
                    error_type=type(exc).__name__,
                    message=exc.message,
                    traceback=tb,
                )
                report["context"] = exc.context
            except Exception as exc:  # noqa: BLE001 - top-level mapping to exit code 1 is the contract
                tb = traceback.format_exc()
                log.error("%s: unexpected %s: %s\n%s", cmd, type(exc).__name__, exc, tb)
                report.update(
                    status="ERROR",
                    exit_code=EXIT_UNEXPECTED,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    traceback=tb,
                )
            report["finished"] = _now_iso()
            exit_code = int(report["exit_code"])
            rank = os.environ.get("RANK")
            if rank in (None, "", "0"):
                names = [report_dir_arg] if isinstance(report_dir_arg, str) else list(report_dir_arg)
                found = next((v for v in (_extract_arg(args, n) for n in names) if v), None)
                report_dir = Path(found or default_report_dir)
                try:
                    _write_report(
                        report_dir,
                        ["report.json", f"report_{cmd}.json"],
                        json_sanitize(report),
                    )
                except (OSError, TypeError, ValueError) as exc:
                    log.error("%s: cannot write report to %s: %s", cmd, report_dir, exc)
                    if exit_code == EXIT_OK:
                        exit_code = EXIT_UNEXPECTED
            for line in summary:
                print(line)  # final CLI summary (allowed by the contract)
            if report["error_type"] is not None:
                print(f"[{cmd}] {report['status']} exit={exit_code} {report['error_type']}: {report['message']}")
            return exit_code

        return wrapper

    return decorator


def format_context(context: Mapping[str, Any]) -> str:
    """Render an error context dict as a compact single-line JSON string for log messages.

    Args:
        context: mapping of JSON-sanitisable values.

    Returns:
        JSON text (non-serialisable values are converted with :func:`json_sanitize`).
    """
    return json.dumps(json_sanitize(dict(context)), ensure_ascii=False, sort_keys=True)
