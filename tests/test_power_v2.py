"""CPU tests of :mod:`dmgcd.power_v2` (protocol 2.0 decision rules and power simulation)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from dmgcd.errors import DataIntegrityError
from dmgcd.power_v2 import (
    OUTCOMES,
    SimSpec,
    calibrate_two_look_boundary,
    classify_outcome,
    ef1dd_from_iou_table,
    estimate_components,
    mde_from_curve,
    simulate_conditional,
    simulate_inconclusive_rule,
    simulate_two_look,
    simulate_unconditional,
    welch_interval,
)


@pytest.mark.parametrize("lo,hi,expected", [
    (0.05, 0.08, "SUPERIOR_RELEVANT"),
    (0.01, 0.05, "SUPERIOR_UNCERTAIN_RELEVANCE"),
    (0.005, 0.02, "SUPERIOR_TRIVIAL"),
    (-0.05, -0.01, "INFERIOR"),
    (-0.01, 0.02, "EQUIVALENT_NO_RELEVANT_GAIN"),
    (-0.01, 0.05, "INCONCLUSIVE"),
    (-0.04, 0.01, "INCONCLUSIVE"),
    (0.0, 0.01, "EQUIVALENT_NO_RELEVANT_GAIN"),
    (-0.02, 0.0, "INCONCLUSIVE"),
])
def test_classify_outcome_cases(lo: float, hi: float, expected: str) -> None:
    assert classify_outcome(lo, hi, sesoi=0.03, ni_margin=0.02) == expected


def test_classify_outcome_is_exhaustive_and_valid() -> None:
    rng = np.random.default_rng(0)
    names = {n for n, _ in OUTCOMES}
    a = rng.uniform(-0.2, 0.2, size=(5000, 2))
    for lo, hi in np.sort(a, axis=1):
        assert classify_outcome(float(lo), float(hi), sesoi=0.03, ni_margin=0.02) in names
    with pytest.raises(DataIntegrityError):
        classify_outcome(0.1, 0.0, sesoi=0.03, ni_margin=0.02)
    with pytest.raises(DataIntegrityError):
        classify_outcome(0.0, 0.1, sesoi=0.0, ni_margin=0.02)


def test_ef1dd_from_iou_table_matches_dice_and_support() -> None:
    df = pd.DataFrame({"IoU_damaged": [0.5, 0.5], "IoU_destroyed": [0.25, 0.25],
                       "px_gt_damaged": [2e4, 0.0], "px_gt_destroyed": [2e4, 2e4]})
    out = ef1dd_from_iou_table(df)
    assert out["eF1_DD"].iloc[0] == pytest.approx((2 / 3 + 0.4) / 2)
    assert out["eF1_DD"].iloc[1] == pytest.approx(0.4)
    with pytest.raises(DataIntegrityError):
        ef1dd_from_iou_table(df.drop(columns=["IoU_damaged"]))


def _synthetic_runs(delta: float = 0.05) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(3)
    for model, shift in (("X", delta), ("Y", 0.0)):
        for s in range(3):
            seed_dev = rng.normal(0, 0.01)
            for e, base in (("e1", 0.2), ("e2", 0.3), ("e3", 0.4)):
                rows.append({"model": model, "run": f"{model}_s{s}", "event": e, "checkpoint": "last",
                             "split": "dev", "eF1_DD": base + shift + seed_dev + rng.normal(0, 0.005)})
    return pd.DataFrame(rows)


def test_estimate_components_recovers_delta() -> None:
    comp = estimate_components(_synthetic_runs(0.05), "X", "Y")
    assert comp["delta_macro"] == pytest.approx(0.05, abs=0.03)
    assert comp["n_runs_x"] == 3 and len(comp["events"]) == 3
    assert comp["tau"] >= 0
    with pytest.raises(DataIntegrityError):
        estimate_components(_synthetic_runs(), "X", "Z")


def test_welch_interval_type_one_error_near_alpha() -> None:
    rng = np.random.default_rng(5)
    mx = rng.normal(0, 1, size=(40000, 3))
    my = rng.normal(0, 1, size=(40000, 3))
    _, lo, hi = welch_interval(mx, my)
    cover = np.mean((lo <= 0) & (hi >= 0))
    assert 0.94 <= cover <= 0.975                  # Welch with df ~ 4 is close to nominal (slightly conservative)


def test_conditional_power_increases_with_seeds_and_delta() -> None:
    p = [simulate_conditional(SimSpec(delta=0.04, n_seeds=n, sigma_macro=0.02), n_rep=4000)["power_L_gt_0"] for n in (2, 5, 10)]
    assert p[0] < p[1] < p[2]
    p0 = simulate_conditional(SimSpec(delta=0.0, n_seeds=5, sigma_macro=0.02), n_rep=20000)["power_L_gt_0"]
    assert p0 < 0.04                               # one-sided rate at delta 0 about alpha/2


def test_bootstrap_with_two_seeds_undercovers() -> None:
    r = simulate_conditional(SimSpec(delta=0.0, n_seeds=2, sigma_macro=0.02), method="bootstrap", n_rep=600, n_boot=200)
    w = simulate_conditional(SimSpec(delta=0.0, n_seeds=2, sigma_macro=0.02), method="welch", n_rep=20000)
    assert r["coverage"] < 0.85 < w["coverage"]


def test_unconditional_power_is_low_with_three_events() -> None:
    r = simulate_unconditional(SimSpec(delta=0.03, n_seeds=5, sigma_macro=0.02, n_events=3, tau=0.04), n_rep=20000)
    assert r["power_L_gt_0"] < 0.3


def test_inconclusive_rule_inflates_type_one_error_without_point_threshold() -> None:
    spec = SimSpec(delta=0.0, n_seeds=3, sigma_macro=0.02)
    r = simulate_inconclusive_rule(spec, threshold=0.03, require_point=False, n_rep=40000)
    assert r["p_pass_sequential"] > r["p_pass_fixed_n"]
    assert r["expected_seeds_per_config"] >= 3


def test_two_look_boundary_controls_type_one_error() -> None:
    crit = calibrate_two_look_boundary(3, 6, sigma_macro=0.02, n_rep=100_000)
    r0 = simulate_two_look(SimSpec(delta=0.0, n_seeds=3, sigma_macro=0.02), 6, crit, n_rep=100_000)
    assert r0["p_reject"] == pytest.approx(0.025, abs=0.004)
    with pytest.raises(DataIntegrityError):
        calibrate_two_look_boundary(3, 3, sigma_macro=0.02)


def test_mde_from_curve() -> None:
    assert mde_from_curve([0.0, 0.02, 0.04], [0.02, 0.6, 0.9]) == pytest.approx(0.02 + 0.2 / 0.3 * 0.02)
    assert math.isinf(mde_from_curve([0.0, 0.02], [0.1, 0.5]))
    assert mde_from_curve([0.01, 0.02], [0.9, 0.95]) == 0.01


def test_simspec_validation() -> None:
    with pytest.raises(DataIntegrityError):
        SimSpec(delta=0.0, n_seeds=1, sigma_macro=0.02).check()


def test_joint_pass_guard_rules() -> None:
    from dmgcd.power_v2 import simulate_joint_pass

    spec = SimSpec(delta=0.03, n_seeds=5, sigma_macro=0.025)
    strict = simulate_joint_pass(spec, n_guards=5, guard_sigma=0.025, guard_rule="ni_lower_bound", n_rep=20000)["p_pass"]
    point = simulate_joint_pass(spec, n_guards=5, guard_sigma=0.025, guard_rule="point_estimate", n_rep=20000)["p_pass"]
    harmed = simulate_joint_pass(spec, n_guards=2, guard_sigma=0.01, guard_rule="point_estimate", guard_delta=-0.04, n_rep=20000)["p_pass"]
    assert strict < 0.01 < point and harmed < 0.01
    with pytest.raises(DataIntegrityError):
        simulate_joint_pass(spec, n_guards=1, guard_sigma=0.01, guard_rule="nope")
