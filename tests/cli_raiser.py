"""Tiny CLI used by test_errors.py: raises the exception named by --exc under @cli_entry."""

from __future__ import annotations

import argparse

from dmgcd import errors
from dmgcd.errors import CliResult, cli_entry


@cli_entry("out", command="cli_raiser")
def main(argv: list[str]) -> CliResult:
    """Raise ``--exc`` (an errors.* class name, ``KeyboardInterrupt``, ``ValueError`` or ``none``)."""
    p = argparse.ArgumentParser()
    p.add_argument("--exc", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.exc == "none":
        return CliResult(status="OK", details={"hello": "world"})
    if args.exc == "KeyboardInterrupt":
        raise KeyboardInterrupt
    if args.exc == "ValueError":
        raise ValueError("boom")
    cls = getattr(errors, args.exc)
    raise cls(f"raised {args.exc}", context={"value": 42})


if __name__ == "__main__":
    raise SystemExit(main())
