"""Model card: complete inputs -> no empty field; a missing / placeholder field -> ModelCardError naming it."""

from __future__ import annotations

from pathlib import Path

import pytest

from dmgcd.data.tables import read_parquet
from dmgcd.model_card import CardInputs, ModelCardError, card_fields, render_model_card, required_fields
from dmgcd.platform_utils import project_root
from package_helpers import make_package_inputs


@pytest.fixture(scope="module")
def card_inputs(tmp_path_factory: pytest.TempPathFactory, stage5_runs: Path, synth_tiles: Path) -> CardInputs:
    inp = make_package_inputs(tmp_path_factory.mktemp("card_inputs"), stage5_runs, synth_tiles)
    excluded = [p for p in (synth_tiles / "excluded.csv", synth_tiles / "meta" / "excluded.csv") if p.is_file()]
    return CardInputs(package_name="dmgcd-M-R-noncommercial-20261201", model="M", run_name="M_s0", seed=0, track_tag="R-noncommercial",
                      config_hash="deadbeef", code_commit="abc1234", hardware="Tesla T4 (sm 7.5)", decision=inp["decision"],
                      summary_seeds=inp["eval"] / "M" / "summary_seeds.csv", per_event_ood=inp["eval"] / "M_s0" / "ood_test" / "metrics_per_event.csv",
                      calibration=inp["calibration"] / "M_s0" / "calibration.json", stress=[inp["stress"]],
                      tag_summary=[inp["gallery"] / "M_s0" / "ood_test" / "tag_summary.csv"], licenses_md=project_root() / "LICENSES.md",
                      manifest=synth_tiles / "manifest_tiles.parquet", splits_file=synth_tiles / "meta" / "splits_bright.yaml",
                      data_config=inp["data_config"], excluded=excluded, precision_lock=project_root() / "configs" / "precision.lock.json", tile_size=32)


def test_complete_card_has_no_empty_field(card_inputs: CardInputs) -> None:
    fields, sources = card_fields(card_inputs)
    assert set(required_fields()) <= set(fields) and set(fields) <= set(sources)
    card = render_model_card(fields, sources)
    assert "$" not in card and "N/A" not in card
    for section in ("## Zamierzone użycie", "## Poza zakresem", "## Dane", "## Ewaluacja", "## Ograniczenia", "## Licencje", "## Reprodukowalność"):
        assert section in card
    assert "komponent ≠ budynek" in card and "Capella" in card and "R-noncommercial" in card
    man = read_parquet(card_inputs.manifest)
    for event in sorted(set(man.loc[man["split"] == "ood_test", "event"])):
        assert event in fields["data_ood_events"] and event in fields["eval_ood_events"]
    assert "Zakres GSD" in fields["limitations"] and "uszkodzony" in fields["limitations"] and "wyrównanie SAR" in fields["limitations"]


@pytest.mark.parametrize("bad", [None, "", "N/A", "  nan "])
def test_missing_or_placeholder_field_raises_with_name(card_inputs: CardInputs, bad: object) -> None:
    fields, sources = card_fields(card_inputs)
    if bad is None:
        fields.pop("eval_calibration")
    else:
        fields["eval_calibration"] = bad
    with pytest.raises(ModelCardError) as ei:
        render_model_card(fields, sources)
    assert ei.value.exit_code == 3 and ei.value.context["field"] == "eval_calibration"
    assert "eval_calibration" in str(ei.value) and "calibration.json" in ei.value.context["source"]
