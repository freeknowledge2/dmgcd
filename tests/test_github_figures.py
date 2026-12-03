"""tools/generate_github_figures.py draws the four README figures from results/ only (CPU, no GPU)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def _load():
    spec = importlib.util.spec_from_file_location("generate_github_figures", REPO / "tools" / "generate_github_figures.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not (RESULTS / "g2" / "decision_round0" / "decision.json").exists(), reason="results/ not present")
def test_figures_from_results(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    gen = _load()
    paths = gen.generate(RESULTS, tmp_path)
    assert [p.name for p in paths] == list(gen.FIGURES)
    for p in paths:
        data = p.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20_000, p.name


@pytest.mark.skipif(not (RESULTS / "g1" / "decision.json").exists(), reason="results/ not present")
def test_derived_iid_mean_is_computed_from_per_event_diff() -> None:
    gen = _load()
    per_event = json.loads((RESULTS / "g1" / "decision.json").read_text(encoding="utf-8"))["bootstrap"]["test_iid"]["F1_any_damage"]["per_event_diff"]
    rest = [v for k, v in per_event.items() if k != gen.DERIVED_EXCLUDE]
    assert gen.derived_iid_mean_without(per_event) == pytest.approx(sum(rest) / len(rest))
    assert gen.DERIVED_EXCLUDE in per_event
