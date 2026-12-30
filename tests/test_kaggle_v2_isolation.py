"""AUD-04: label statistics of the draw (per-tile / per-event pixel and component counts) never leave Kaggle.

What is tested: the download filter of kaggle_v2.ps1 (``$FetchPattern``) and the redacted manifest written by K01.
What is NOT claimed: a cryptographic protection. The full DATASET_MANIFEST.json and composition.csv stay in the
owner's private Kaggle notebook output, which the owner's account can open; the isolation is procedural.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kaggle" / "v2"))



def fetch_pattern() -> re.Pattern[str]:
    """``$FetchPattern`` exactly as kaggle_v2.ps1 builds it ('...' + '...' concatenation of single-quoted strings)."""
    text = (ROOT / "tools" / "kaggle" / "v2" / "kaggle_v2.ps1").read_text(encoding="ascii")
    block = re.search(r"^\$FetchPattern = (.*?\)\$')$", text, re.S | re.M)
    assert block, "FetchPattern assignment not found"
    return re.compile("".join(re.findall(r"'([^']*)'", block.group(1))))


def test_fetch_pattern_excludes_label_statistics() -> None:
    pat = fetch_pattern()
    for denied in ("k01/bright_v2/DATASET_MANIFEST.json", "bright_v2/composition.csv", "DATASET_MANIFEST.json", "composition.csv",
                   "k01/bright_v2/train/turkey-earthquake_00000001_building_damage.tif", "x00/smoke/run_m/last.pt",
                   "folds/fold_stats_B.json",
                   # plan.json holds per-event compressed mask sizes (target_compressed), a proxy of labelled area (K01 2026-12-30)
                   "k01/plan/plan.json"):
        assert not pat.search(denied), denied
    for allowed in ("k01/DATASET_MANIFEST_REDACTED.json", "k01/stage_report.json", "k02/folds/fold_B.txt", "k02/folds/fold_stats_TA.json",
                    "k02/folds/folds_v2_frozen.json", "x00/x00_summary.json"):
        assert pat.search(allowed), allowed


def test_k01_redacted_manifest_has_no_label_statistics() -> None:
    from k01_data import redacted_manifest

    man = {"totals": {"n_tiles": 3, "bytes": 10},
           "events": {"a-flood": {"n_tiles": 2, "px": {"2": 5}, "components": {"2": 1}}, "b-fire": {"n_tiles": 1, "px": {}, "components": {}}},
           "files": [{"path": "x", "sha256": "0" * 64}],
           "tiles": [{"tile_id": "a-flood_1", "px": {"2": 5}, "components": {"2": 1}}]}
    red = redacted_manifest(man, "f" * 64)
    blob = json.dumps(red)
    assert red["events_n_tiles"] == {"a-flood": 2, "b-fire": 1} and red["manifest_sha256"] == "f" * 64
    assert red["files_sha256"] == {"x": "0" * 64} and '"bytes": 10' in blob and blob.count('"bytes"') == 1
    assert '"px"' not in blob and '"components"' not in blob and "tiles" not in {k for k in red if k != "n_tiles"}
    src = (ROOT / "tools" / "kaggle" / "v2" / "k01_data.py").read_text(encoding="utf-8")
    assert "class_px_total" not in src and "components_total" not in src  # all-event totals minus fold_stats_TA = fold-B totals
