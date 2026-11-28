"""Stand-in for a training job (tests/test_procs.py): sleeps, then exits with ``--code``.

On SIGTERM / SIGBREAK / SIGINT it writes ``<run-dir>/signalled`` and exits with 130. Unknown arguments
(``--device``, ``--num-workers``, ``--procs-per-node`` added by GpuSlotRunner) are accepted and recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--code", type=int, default=0)
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--run-dir", type=Path, required=True)
    args, extra = p.parse_known_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)

    def on_signal(signum: int, frame: object) -> None:
        (args.run_dir / "signalled").write_text(str(signum), encoding="utf-8")
        sys.exit(130)

    for name in ("SIGTERM", "SIGBREAK", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)
    (args.run_dir / "argv.json").write_text(json.dumps({"extra": extra, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), encoding="utf-8")
    (args.run_dir / "ready").write_text("1", encoding="utf-8")
    print(f"dummy job sleeping {args.sleep}s then exit {args.code}", flush=True)
    end = time.monotonic() + args.sleep
    while time.monotonic() < end:
        time.sleep(0.05)
    return args.code


if __name__ == "__main__":
    raise SystemExit(main())
