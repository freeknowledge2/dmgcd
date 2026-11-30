"""Calibration: temperature recovery (logits x3 -> T ≈ 3), ECE drops, calibrated data -> ECE ≈ 0, CLI guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dmgcd.calibration import CalibAccumulator, Reservoir, check_temperature, fit_temperature, main
from dmgcd.errors import QualityGateError


def _calibrated(n: int = 200_000, c: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits whose softmax is the true class distribution of the sampled targets."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, c, generator=g) * 1.5
    y = torch.multinomial(torch.softmax(z, dim=1), 1, generator=g).squeeze(1)
    return z, y


def _ece(probs: torch.Tensor, y: torch.Tensor, kind: str) -> float:
    acc = CalibAccumulator(kind)
    acc.update(probs, y)
    return acc.result()["ECE"]


def test_scaled_logits_recover_temperature_and_ece_drops() -> None:
    z, y = _calibrated()
    t = fit_temperature(z * 3.0, y, binary=False)
    assert t == pytest.approx(3.0, rel=0.10)
    before = _ece(torch.softmax(z * 3.0, 1), y, "multiclass")
    after = _ece(torch.softmax(z * 3.0 / t, 1), y, "multiclass")
    assert after < before


def test_calibrated_synthetic_has_ece_near_zero_and_binary_head() -> None:
    z, y = _calibrated()
    assert _ece(torch.softmax(z, 1), y, "multiclass") < 0.01
    g = torch.Generator().manual_seed(1)
    logit = torch.randn(200_000, generator=g) * 2.0
    yb = torch.bernoulli(torch.sigmoid(logit), generator=g)
    assert _ece(torch.sigmoid(logit), yb, "binary") < 0.01
    t = fit_temperature(logit * 0.5, yb, binary=True)
    assert t == pytest.approx(0.5, rel=0.10)
    res = CalibAccumulator("binary")
    res.update(torch.sigmoid(logit), yb)
    r = res.result()
    assert 0 < r["Brier"] < 0.25 and r["NLL"] > 0 and r["MCE"] >= r["ECE"] and sum(r["bins"]["count"]) == r["n"]


def test_reservoir_is_uniform_bounded_and_deterministic() -> None:
    def sample() -> torch.Tensor:
        res = Reservoir(1000, seed=0)
        for start in range(0, 20_000, 3000):
            x = torch.arange(start, min(start + 3000, 20_000), dtype=torch.float32)
            res.add(x.view(-1, 1), x.long())
        x, y = res.data()
        assert x.shape == (1000, 1) and res.seen == 20_000 and torch.equal(x[:, 0].long(), y)
        return y

    a, b = sample(), sample()
    assert torch.equal(torch.sort(a).values, torch.sort(b).values)
    assert 7000 < float(a.float().mean()) < 13000  # uniform over 0..19999, not the first batch


def test_pathological_temperature_is_exit_8() -> None:
    assert check_temperature("T_dmg", 1.3) == 1.3
    for bad in (0.01, 25.0, float("nan")):
        with pytest.raises(QualityGateError) as ei:
            check_temperature("T_dmg", bad)
        assert ei.value.exit_code == 8


def test_cli_on_tiny_run(stage5_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "cal"
    args = ["--run-dir", str(stage5_runs / "M_s0"), "--fit-split", "val_iid", "--eval-splits", "test_iid,ood_test",
            "--device", "cpu", "--num-workers", "0", "--out", str(out)]
    code = main(args)
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    if code == 8:  # a 20-iteration model can be pathologically calibrated: the guard must say so
        assert "patologiczna" in rep["message"]
        return
    assert code == 0, rep.get("message")
    temp = json.loads((out / "M_s0" / "temperature.json").read_text(encoding="utf-8"))
    assert 0.05 <= temp["T_dmg"] <= 20 and temp["fit_split"] == "val_iid"
    cal = json.loads((out / "M_s0" / "calibration.json").read_text(encoding="utf-8"))
    assert set(cal["metrics"]) == {"val_iid", "test_iid", "ood_test"}
    for split in cal["metrics"]:
        for head in ("dmg", "loc"):
            assert (out / "M_s0" / f"reliability_{head}_{split}.png").is_file()
    # NLL on the fit split cannot rise after fitting T on (a sample of) it
    m = cal["metrics"]["val_iid"]["loc"]
    assert m["after"]["NLL"] <= m["before"]["NLL"] + 1e-6


def test_fit_on_ood_is_exit_6(stage5_runs: Path, tmp_path: Path) -> None:
    for split in ("ood_test", "ood_ext"):
        assert main(["--run-dir", str(stage5_runs / "M_s0"), "--fit-split", split, "--device", "cpu", "--out", str(tmp_path / split)]) == 6
