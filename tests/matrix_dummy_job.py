"""Stand-in for ``dmgcd.train`` / ``dmgcd.evaluate_run`` in run_matrix tests (started by the real GpuSlotRunner).

Records its arguments in ``<run-dir>/calls.jsonl``. As a training job it writes ``run_state.json`` and
``final_report.json`` with status ``completed`` (or the status given by ``<run-dir>/next_status``) and exits
with the code in ``<run-dir>/next_code`` (default 0); as an evaluation job (``--splits`` present) it exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--splits", default=None)
    args, extra = p.parse_known_args()
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "calls.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"argv": sys.argv[1:], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                             "kind": "eval" if args.splits else "train"}) + "\n")
    if args.splits:
        return 0
    status = (run_dir / "next_status").read_text(encoding="utf-8").strip() if (run_dir / "next_status").is_file() else "completed"
    code = int((run_dir / "next_code").read_text(encoding="utf-8").strip()) if (run_dir / "next_code").is_file() else 0
    (run_dir / "run_state.json").write_text(json.dumps({"status": status, "step": 10}), encoding="utf-8")
    if status == "completed":
        (run_dir / "final_report.json").write_text(json.dumps({"status": "completed", "step": 10, "config_hash": "from-dummy"}), encoding="utf-8")
    print(f"dummy train -> {status}, exit {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
