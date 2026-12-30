"""Fail-closed USD ledger for Modal (amendment A5): reservation, refusal, settle-once, reconcile-up-only."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "modal"))

from modal_ledger import Ledger, SpendBudgetError, hourly_rate_usd  # noqa: E402


def test_rate_matches_public_price_list() -> None:
    assert hourly_rate_usd("A100-40GB", 4, 24) == pytest.approx(0.000608 * 3600 + 4 * 0.0000131 * 3600 + 24 * 0.00000222 * 3600)
    with pytest.raises(SpendBudgetError):
        hourly_rate_usd("A100", 4, 24)  # ambiguous: Modal may upgrade it to 80 GB


def test_reservation_counts_until_settled_and_refuses_over_cap(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "modal_spend.json", cap_usd=10.0)
    e1 = led.reserve("X01", gpu="A100-40GB", cpu_cores=4, mem_gib=24, timeout_s=2 * 3600)  # ~5.65 USD with margin
    assert led.summary()["open_reservations_usd"] == pytest.approx(e1["reserved_usd"])
    with pytest.raises(SpendBudgetError) as ei:
        led.reserve("X02", gpu="A100-40GB", cpu_cores=4, mem_gib=24, timeout_s=2 * 3600)
    assert ei.value.exit_code == 5
    led.settle(e1["id"], client_wall_s=1800, outcome="ok")
    assert led.summary()["spent_usd"] == pytest.approx(round(e1["rate_usd_per_h"] * 0.5, 4))
    led.reserve("X02", gpu="A100-40GB", cpu_cores=4, mem_gib=24, timeout_s=2 * 3600)  # fits after settling
    with pytest.raises(SpendBudgetError):
        led.settle(e1["id"], client_wall_s=10, outcome="again")


def test_reconcile_only_raises_cost_and_cap_cannot_exceed_owner_limit(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.json")
    e = led.reserve("X00", gpu="A100-40GB", cpu_cores=4, mem_gib=24, timeout_s=3600)
    led.settle(e["id"], client_wall_s=3600, outcome="ok")
    assert led.reconcile(e["id"], 0.01)["cost_usd"] == pytest.approx(e["rate_usd_per_h"], abs=1e-4)
    assert led.reconcile(e["id"], 9.0)["cost_usd"] == 9.0
    with pytest.raises(SpendBudgetError):
        Ledger(tmp_path / "x.json", cap_usd=31.0)
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(SpendBudgetError):
        Ledger(tmp_path / "bad.json").summary()
