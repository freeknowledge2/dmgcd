"""Power / MDE analysis of research protocol 2.0 from the light 1.x result tables (Phase 01, P01-1). CPU only.

``python tools/research_v2/power_analysis.py [--results results] [--out reports/v2/power] [--seed 20261216]``

Inputs: ``results/g0/g0_stage4/g0_per_event.csv`` (A_r34 vs B, 3 seeds, last.pt) and
``results/g0/g0_with_optical/g0_per_event.csv`` (A_r34 vs A_optical_only, 2 seeds). eF1-DD is derived exactly from
the stored all-pixel IoU (F1 = 2 IoU / (1 + IoU)); support uses a 10 000 px proxy because 1.x stored no component
counts. Outputs ``power_analysis_results.json`` and ``power_tables.md`` in ``--out``. Deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmgcd.errors import CliResult, DataIntegrityError, cli_entry
from dmgcd.io_utils import atomic_write_json, atomic_write_text
from dmgcd.power_v2 import (
    SimSpec,
    calibrate_two_look_boundary,
    ef1dd_from_iou_table,
    estimate_components,
    mde_from_curve,
    simulate_conditional,
    simulate_inconclusive_rule,
    simulate_two_look,
    simulate_unconditional,
)

SEEDS = (2, 3, 5, 10)
SIGMA_MACRO = (0.015, 0.025, 0.040)
SCENE_SD = (0.0, 0.01)
DELTAS = tuple(round(x, 4) for x in np.arange(0.0, 0.1501, 0.005))
EVENTS = (3, 4, 5, 7)
TAUS = (0.0, 0.03, 0.06)
SIGMA_EVENT_SEED = 0.05
SESOI = 0.03
NI_MARGIN = 0.02


def _components(results: Path) -> dict[str, Any]:
    p4 = results / "g0" / "g0_stage4" / "g0_per_event.csv"
    pw = results / "g0" / "g0_with_optical" / "g0_per_event.csv"
    for p in (p4, pw):
        if not p.is_file():
            raise DataIntegrityError(f"missing 1.x table {p}", context={"path": str(p)})
    s4 = ef1dd_from_iou_table(pd.read_csv(p4))
    wo = ef1dd_from_iou_table(pd.read_csv(pw))
    out: dict[str, Any] = {}
    for split_name, split in (("ood_test", "ood_test"), ("test_iid", "test_iid"), ("all", ["ood_test", "test_iid"])):
        out[f"A_r34_vs_B__{split_name}"] = estimate_components(s4, "A_r34", "B", split=split)
        out[f"A_r34_vs_optical_only__{split_name}"] = estimate_components(wo, "A_r34", "A_optical_only", split=split)
    return out


def _conditional_grid(seed: int, n_rep: int) -> list[dict[str, Any]]:
    rows = []
    for sig in SIGMA_MACRO:
        for sc in SCENE_SD:
            for n in SEEDS:
                powers = [simulate_conditional(SimSpec(delta=d, n_seeds=n, sigma_macro=sig, scene_sd=sc), n_rep=n_rep,
                                               sesoi=SESOI, ni_margin=NI_MARGIN, seed=seed)["power_L_gt_0"] for d in DELTAS]
                at_sesoi = simulate_conditional(SimSpec(delta=SESOI, n_seeds=n, sigma_macro=sig, scene_sd=sc), n_rep=n_rep,
                                                sesoi=SESOI, ni_margin=NI_MARGIN, seed=seed)
                rows.append({"sigma_macro": sig, "scene_sd": sc, "n_seeds": n, "mde_80": mde_from_curve(DELTAS, powers),
                             "mde_90": mde_from_curve(DELTAS, powers, target=0.9),
                             "power_at_sesoi": at_sesoi["power_L_gt_0"],
                             "p_v11_rule_at_sesoi": at_sesoi["p_point_ge_sesoi_and_L_gt_0"],
                             "outcomes_at_sesoi": at_sesoi["outcomes"], "ci_width_at_sesoi": at_sesoi["mean_ci_width"]})
    return rows


def _unconditional_grid(seed: int, n_rep: int) -> list[dict[str, Any]]:
    rows = []
    for e in EVENTS:
        for tau in TAUS:
            for n in SEEDS:
                powers = [simulate_unconditional(SimSpec(delta=d, n_seeds=n, sigma_macro=0.02, n_events=e, tau=tau,
                                                         sigma_event_seed=SIGMA_EVENT_SEED), n_rep=n_rep, seed=seed)["power_L_gt_0"]
                          for d in DELTAS]
                maj = simulate_unconditional(SimSpec(delta=SESOI, n_seeds=n, sigma_macro=0.02, n_events=e, tau=tau,
                                                     sigma_event_seed=SIGMA_EVENT_SEED), n_rep=n_rep, seed=seed)
                rows.append({"n_events": e, "tau": tau, "n_seeds": n, "mde_80": mde_from_curve(DELTAS, powers),
                             "power_at_sesoi": maj["power_L_gt_0"], "p_majority_positive_at_sesoi": maj["p_majority_events_positive"]})
    return rows


def _bootstrap_check(seed: int) -> list[dict[str, Any]]:
    rows = []
    for n in SEEDS:
        b = simulate_conditional(SimSpec(delta=0.0, n_seeds=n, sigma_macro=0.025), method="bootstrap", n_rep=2000, n_boot=400, seed=seed)
        w = simulate_conditional(SimSpec(delta=0.0, n_seeds=n, sigma_macro=0.025), method="welch", n_rep=20000, seed=seed)
        rows.append({"n_seeds": n, "coverage_bootstrap": b["coverage"], "coverage_welch": w["coverage"],
                     "type1_one_sided_bootstrap": b["power_L_gt_0"], "type1_one_sided_welch": w["power_L_gt_0"],
                     "width_bootstrap": b["mean_ci_width"], "width_welch": w["mean_ci_width"]})
    return rows


def _sequential_check(seed: int) -> dict[str, Any]:
    inc = []
    for n in (2, 3, 5):
        for req in (True, False):
            for d in (0.0, SESOI):
                r = simulate_inconclusive_rule(SimSpec(delta=d, n_seeds=n, sigma_macro=0.025), threshold=SESOI,
                                               require_point=req, n_rep=100_000, seed=seed)
                inc.append({k: r[k] for k in ("threshold", "require_point", "p_pass_sequential", "p_pass_fixed_n",
                                              "p_pass_fixed_n_plus_1", "p_inconclusive_first_look", "expected_seeds_per_config")}
                           | {"n_seeds": n, "delta": d})
    two = []
    for n1, n2 in ((2, 4), (3, 6), (5, 10)):
        crit = calibrate_two_look_boundary(n1, n2, sigma_macro=0.025, n_rep=200_000, seed=seed)
        for d in (0.0, 0.02, SESOI, 0.05):
            r = simulate_two_look(SimSpec(delta=d, n_seeds=n1, sigma_macro=0.025), n2, crit, n_rep=100_000, seed=seed + 1)
            two.append({"n1": n1, "n2": n2, "crit": crit, "delta": d, "p_reject": r["p_reject"],
                        "expected_seeds_per_config": r["expected_seeds_per_config"]})
    return {"inconclusive_rule_v11": inc, "two_look_pocock_mc": two}


def _md(res: dict[str, Any]) -> str:
    lines = ["# Power / MDE tables (generated by tools/research_v2/power_analysis.py)", ""]
    lines.append("## Variance components from 1.x (eF1-DD, last.pt, pixel-proxy support)\n")
    lines.append("| comparison | events | delta_macro | sigma_macro X | sigma_macro Y | tau | within-event seed SD | rho |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k, c in res["components"].items():
        lines.append(f"| {k} | {len(c['events'])} | {c['delta_macro']:.4f} | {c['sigma_macro_x']:.4f} | {c['sigma_macro_y']:.4f} | "
                     f"{c['tau']:.4f} | {c['pooled_within_event_seed_sd']:.4f} | {c['rho_seed_across_events']:.3f} |")
    lines.append("\n## Conditional (fold events fixed), Welch on per-seed macro, alpha 0.05 two-sided\n")
    lines.append("| sigma_macro | scene_sd | seeds | MDE80 | MDE90 | power at SESOI 0.03 | P(v1.1 rule) at SESOI | CI width at SESOI |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in res["conditional"]:
        lines.append(f"| {r['sigma_macro']} | {r['scene_sd']} | {r['n_seeds']} | {r['mde_80']:.3f} | {r['mde_90']:.3f} | "
                     f"{r['power_at_sesoi']:.3f} | {r['p_v11_rule_at_sesoi']:.3f} | {r['ci_width_at_sesoi']:.3f} |")
    lines.append("\n## Unconditional (events random), one-sample t over events\n")
    lines.append("| events | tau | seeds | MDE80 | power at SESOI | P(majority of events > 0) at SESOI |")
    lines.append("|---|---|---|---|---|---|")
    for r in res["unconditional"]:
        lines.append(f"| {r['n_events']} | {r['tau']} | {r['n_seeds']} | {r['mde_80']:.3f} | {r['power_at_sesoi']:.3f} | "
                     f"{r['p_majority_positive_at_sesoi']:.3f} |")
    lines.append("\n## Bootstrap vs Welch at delta 0 (sigma_macro 0.025)\n")
    lines.append("| seeds | coverage bootstrap | coverage Welch | one-sided type I bootstrap | one-sided type I Welch |")
    lines.append("|---|---|---|---|---|")
    for r in res["bootstrap_check"]:
        lines.append(f"| {r['n_seeds']} | {r['coverage_bootstrap']:.3f} | {r['coverage_welch']:.3f} | "
                     f"{r['type1_one_sided_bootstrap']:.3f} | {r['type1_one_sided_welch']:.3f} |")
    lines.append("\n## v1.1 INCONCLUSIVE rule (+1 seed) vs fixed n (sigma_macro 0.025)\n")
    lines.append("| seeds | delta | point>=SESOI required | P(pass) sequential | fixed n | fixed n+1 | E[seeds] |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in res["sequential"]["inconclusive_rule_v11"]:
        lines.append(f"| {r['n_seeds']} | {r['delta']} | {r['require_point']} | {r['p_pass_sequential']:.4f} | "
                     f"{r['p_pass_fixed_n']:.4f} | {r['p_pass_fixed_n_plus_1']:.4f} | {r['expected_seeds_per_config']:.2f} |")
    lines.append("\n## Two-look Pocock-type design (Monte Carlo calibrated, one-sided alpha 0.025)\n")
    lines.append("| n1 | n2 | crit | delta | P(reject) | E[seeds] |")
    lines.append("|---|---|---|---|---|---|")
    for r in res["sequential"]["two_look_pocock_mc"]:
        lines.append(f"| {r['n1']} | {r['n2']} | {r['crit']:.3f} | {r['delta']} | {r['p_reject']:.4f} | {r['expected_seeds_per_config']:.2f} |")
    return "\n".join(lines) + "\n"


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("reports/v2/power"))
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--n-rep", type=int, default=20_000)
    return ap.parse_args(argv)


@cli_entry("out", command="power_analysis_v2")
def main(argv: list[str] | None = None) -> CliResult:
    """Run the analysis and write the JSON and Markdown outputs."""
    args = _parse(list(sys.argv[1:] if argv is None else argv))
    res: dict[str, Any] = {"seed": args.seed, "n_rep": args.n_rep, "sesoi": SESOI, "ni_margin": NI_MARGIN,
                           "deltas": list(DELTAS), "sigma_event_seed": SIGMA_EVENT_SEED,
                           "support_note": "1.x tables: support = 10000 px proxy, not component counts"}
    res["components"] = _components(args.results)
    res["conditional"] = _conditional_grid(args.seed, args.n_rep)
    res["unconditional"] = _unconditional_grid(args.seed, args.n_rep)
    res["bootstrap_check"] = _bootstrap_check(args.seed)
    res["sequential"] = _sequential_check(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "power_analysis_results.json", res)
    atomic_write_text(args.out / "power_tables.md", _md(res))
    return CliResult(status="OK", details={"out": str(args.out)}, summary=[f"wrote {args.out}/power_analysis_results.json"])


if __name__ == "__main__":
    raise SystemExit(main())
