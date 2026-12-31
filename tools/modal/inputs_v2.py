"""Which fetched Kaggle stage folders go to the Modal Volume (shared by app_v2.upload_inputs and connector_driver)."""

from __future__ import annotations

import json
from pathlib import Path

STAGES = ("K00", "K01", "K02", "K03")
UPLOAD_EXCLUDE = ("DATASET_MANIFEST.json", "composition.csv", "plan.json")  # AUD-04: per-event label/size data stays on Kaggle
MAX_FILE_BYTES = 50_000_000


def stage_dirs(stage_root: Path) -> dict[str, Path]:
    """For each of K00-K03 the folder of its newest ``stage_report.json`` under ``stage_root`` (any depth, e.g.
    ``reports/K01/output/k01``). A stage without a report is an error: the Modal side needs all four."""
    found: dict[str, tuple[str, Path]] = {}
    for p in stage_root.rglob("stage_report.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            raise RuntimeError(f"unreadable stage report {p}: {e}") from e
        st = r.get("stage")
        if st in STAGES and (st not in found or r.get("finished", "") > found[st][0]):
            found[st] = (r.get("finished", ""), p.parent)
    missing = [s for s in STAGES if s not in found]
    if missing:
        raise RuntimeError(f"no stage_report.json for {missing} under {stage_root}: fetch those stages first")
    return {s: d for s, (_, d) in sorted(found.items())}


def upload_plan(stage_root: Path) -> list[tuple[Path, str]]:
    """(local file, Volume path) for every light file of the newest K00-K03 folders; a stage without files is an error."""
    plan: list[tuple[Path, str]] = []
    for s, d in stage_dirs(stage_root).items():
        files = [p for p in sorted(d.rglob("*")) if p.is_file() and p.stat().st_size < MAX_FILE_BYTES and p.name not in UPLOAD_EXCLUDE]
        if not files:
            raise RuntimeError(f"stage folder {d} of {s} has no files to upload")
        plan += [(p, f"/input/kaggle/{s.lower()}/{p.relative_to(d).as_posix()}") for p in files]
    return plan
