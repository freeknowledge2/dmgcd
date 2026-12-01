"""Stress curves: stratified subsample, perturbations, CSV / plots / shift report on tiny runs."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch

from dmgcd.stress import DEFAULT_FAMILIES, PERTURBATIONS, ablation_report, main, perturb, shift_report, stratified_subsample


def test_stratified_subsample_is_proportional_and_deterministic() -> None:
    frame = pd.DataFrame({"tile_id": [f"t{i:03d}" for i in range(100)], "event": ["a"] * 70 + ["b"] * 20 + ["c"] * 10})
    pick = stratified_subsample(frame, 10)
    assert pick == stratified_subsample(frame.sample(frac=1, random_state=3), 10) and len(pick) == 10
    ev = frame.set_index("tile_id").loc[pick, "event"].value_counts().to_dict()
    assert ev == {"a": 7, "b": 2, "c": 1}
    assert stratified_subsample(frame, 500) == sorted(frame["tile_id"])


def test_perturbations() -> None:
    g = torch.Generator().manual_seed(0)
    pre = torch.rand(2, 3, 32, 32, generator=g)
    post = torch.rand(2, 1, 32, 32, generator=g)
    p0, q0 = perturb(pre, post, "shift_px", 0.0, g)
    assert p0 is pre and q0 is post
    _, q = perturb(pre, post, "shift_px", 2.0, g)
    assert torch.allclose(q[:, :, 2:, 2:], post[:, :, :-2, :-2], atol=1e-5)
    _, q = perturb(pre, post, "speckle_looks", 1.0, torch.Generator().manual_seed(1))
    _, q2 = perturb(pre, post, "speckle_looks", 1.0, torch.Generator().manual_seed(1))
    assert torch.equal(q, q2) and not torch.equal(q, post) and float(q.min()) >= 0 and float(q.max()) <= 1
    assert perturb(pre, post, "speckle_looks", math.inf, g)[1] is post
    p, _ = perturb(pre, post, "haze_alpha", 0.6, g)
    assert float(p.mean()) > float(pre.mean())
    p, _ = perturb(pre, post, "gamma", 1.6, g)
    assert float(p.mean()) < float(pre.mean())
    with pytest.raises(ValueError):
        perturb(pre, post, "rain", 1.0, g)
    assert perturb(pre, post, "post_ablation", 0.0, g)[1] is post
    c = perturb(pre, post, "post_ablation", 1.0, g)[1]
    assert torch.allclose(c[0], post[0].mean().expand_as(c[0])) and perturb(pre, post, "post_ablation", 1.0, g)[0] is pre
    assert torch.equal(perturb(pre, post, "post_ablation", 2.0, g)[1], torch.roll(post, 1, dims=0))
    assert torch.equal(perturb(pre[:1], post[:1], "post_ablation", 2.0, g)[1], torch.flip(post[:1], (-2, -1)))
    b = perturb(pre, post, "post_ablation", 3.0, g)[1]
    assert float(b.std()) < float(post.std())


def test_shift_report_states_result_honestly() -> None:
    rows = []
    for model, d4 in (("A_r34", 0.10), ("A_noshift", 0.05)):
        for seed in (0, 1):
            rows += [{"model": model, "seed": seed, "split": "ood_test", "family": "shift_px", "level": 0.0, "score": 0.5},
                     {"model": model, "seed": seed, "split": "ood_test", "family": "shift_px", "level": 4.0, "score": 0.5 - d4}]
    rep = shift_report(pd.DataFrame(rows))
    assert rep["per_model"]["A_r34"]["ood_test"]["drop_mean"] == pytest.approx(0.10)
    assert rep["comparison"][0]["outcome"] == "augmentacja przesunięć NIE zmniejsza spadku"
    # one seed in a group, or a difference inside the seed noise -> no verdict either way
    one = pd.DataFrame([r for r in rows if not (r["model"] == "A_noshift" and r["seed"] == 1)])
    assert shift_report(one)["comparison"][0]["outcome"] == "nierozstrzygnięte"
    noisy = pd.DataFrame(rows).copy()
    noisy.loc[(noisy["model"] == "A_r34") & (noisy["seed"] == 1) & (noisy["level"] == 4.0), "score"] = 0.5
    noisy.loc[(noisy["model"] == "A_noshift") & (noisy["seed"] == 1) & (noisy["level"] == 4.0), "score"] = 0.3
    assert shift_report(noisy)["comparison"][0]["outcome"] == "nierozstrzygnięte"


def test_cli_on_tiny_runs(stage5_runs: Path, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    shutil.copytree(stage5_runs / "M_s0", runs / "A_r34_s0")
    shutil.copytree(stage5_runs / "M_s1", runs / "A_r34_s1")
    shutil.copytree(stage5_runs / "M_s0", runs / "A_noshift_s0")
    out = tmp_path / "stress"
    arg = ",".join(str(runs / n) for n in ("A_r34_s0", "A_r34_s1", "A_noshift_s0"))
    assert main(["--runs", arg, "--splits", "ood_test", "--max-tiles", "6", "--device", "cpu", "--num-workers", "0", "--out", str(out)]) == 0
    df = pd.read_csv(out / "stress.csv")
    n_levels = sum(len(PERTURBATIONS[f]) for f in DEFAULT_FAMILIES)
    assert len(df) == 3 * n_levels and set(df["n_tiles"]) == {6}
    clean = df[(df["family"] == "shift_px") & (df["level"] == 0.0)].set_index("run")["score"]
    gam = df[(df["family"] == "gamma") & (df["level"] == 1.0)].set_index("run")["score"]
    assert clean.equals(gam)  # the clean condition is shared by all families
    a0 = df[(df["run"] == "A_r34_s0")].reset_index(drop=True)
    n0 = df[(df["run"] == "A_noshift_s0")].reset_index(drop=True)
    assert a0["score"].equals(n0["score"])  # same weights, same tiles, same noise -> identical curves
    assert (out / "stress_ood_test.png").is_file()
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["details"]["shift"]["comparison"][0]["with_aug"] == "A_r34"
    assert rep["details"]["shift"]["comparison"][0]["outcome"] == "nierozstrzygnięte"  # A_noshift has one seed
    assert main(["--runs", str(tmp_path / "nope"), "--device", "cpu", "--out", str(out)]) == 6


def test_sar_ablation_family_only(stage5_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "abl"
    assert main(["--runs", str(stage5_runs / "M_s0"), "--splits", "ood_test", "--max-tiles", "6", "--families", "post_ablation",
                 "--device", "cpu", "--num-workers", "0", "--out", str(out)]) == 0
    df = pd.read_csv(out / "stress.csv")
    assert set(df["family"]) == {"post_ablation"} and sorted(df["level"]) == [0.0, 1.0, 2.0, 3.0]
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))["details"]
    assert set(rep["sar_ablation"]["M"]["ood_test"]) == {"unchanged", "constant_mean", "other_tile", "coarse_1_32"}
    assert ablation_report(df) == rep["sar_ablation"]
    assert main(["--runs", str(stage5_runs / "M_s0"), "--families", "rain", "--device", "cpu", "--out", str(out)]) == 1
