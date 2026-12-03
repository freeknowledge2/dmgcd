"""Figures for the README, drawn ONLY from the light result files in ``results/`` (no hard-coded results).

``python tools/generate_github_figures.py [--results results] [--out docs/figures]``

The only numbers not read from ``results/`` are the pre-registered gate thresholds, taken from
:data:`dmgcd.gates.G1` (min_delta) and :data:`dmgcd.gates.G2` (repair / pass IoU_damaged, pass mIoU).

Outputs (300 DPI PNG, matplotlib Agg, deterministic):
  fig1_g0_baseline_iid_vs_ood.png        G0: models A_r34 / B / A_noshift, last.pt, macro over events (results/g0/g0_stage4)
  fig2_g1_sar_vs_optical_ci.png          G1: Δ (SAR − optical-only) with 95 % CI, and Δ per event (results/g1/decision.json)
  fig3_g2_bright_official_calibration.png G2: official BRIGHT metrics, round 0 / round 1 × last / best (results/g2)
  fig4_gates_decision_flow.png           G0 → G1 → G2 → STOP_I3 with the numbers of the decisions
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dmgcd.gates import G1, G2  # noqa: E402

log = logging.getLogger("generate_github_figures")

FIGURES = (
    "fig1_g0_baseline_iid_vs_ood.png",
    "fig2_g1_sar_vs_optical_ci.png",
    "fig3_g2_bright_official_calibration.png",
    "fig4_gates_decision_flow.png",
)
DPI = 300
SPLIT_LABEL = {"test_iid": "test_iid (seen events)", "ood_test": "ood_test (unseen events)"}
COLORS = {"A_r34": "#1f77b4", "B": "#ff7f0e", "A_noshift": "#7f7f7f", "test_iid": "#1f77b4", "ood_test": "#d62728"}
DERIVED_EXCLUDE = "la_palma-volcano"


def _style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": ":", "legend.frameon": False, "svg.hashsalt": "dmgcd",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    })


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _macro(results: Path) -> list[dict[str, str]]:
    with open(results / "g0" / "g0_stage4" / "g0_macro.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _macro_value(rows: list[dict[str, str]], model: str, split: str, metric: str, ckpt: str = "last") -> tuple[float, float, int]:
    for r in rows:
        if (r["model"], r["split"], r["metric"], r["checkpoint"]) == (model, split, metric, ckpt):
            sd = float(r["macro_sd"]) if r["macro_sd"] not in ("", "nan") else 0.0
            return float(r["macro_mean"]), sd, int(r["n_runs"])
    raise KeyError(f"g0_macro.csv has no row {model}/{split}/{metric}/{ckpt}")


def _g0_comparison(results: Path, x: str, y: str, split: str, metric: str, ckpt: str = "last") -> dict[str, Any]:
    for c in _json(results / "g0" / "g0_stage4" / "g0_baseline.json")["comparisons"]:
        if (c["x"], c["y"], c["split"], c["metric"], c["checkpoint"]) == (x, y, split, metric, ckpt):
            return c
    raise KeyError(f"g0_baseline.json has no comparison {x}-{y}/{split}/{metric}/{ckpt}")


def _g2_metrics(results: Path) -> dict[str, dict[str, float]]:
    """``{label: metrics}`` for round 0 / round 1 × last (decision.json) / best (eval_summary.json, test_iid)."""
    out: dict[str, dict[str, float]] = {}
    for rnd, rd, name in ((0, "A_official_s0", "round 0 (legacy SAR aug)"), (1, "A_official_sar_none_s0", "round 1 (SAR aug none)")):
        dec = _json(results / "g2" / f"decision_round{rnd}" / "decision.json")
        out[f"{name}, last"] = dec["metrics"]
        best = _json(results / "g2" / "runs" / rd / "eval_summary.json")["test_iid"]["global"]["research"]
        out[f"{name}, best"] = best
    return out


def derived_iid_mean_without(per_event: dict[str, float], exclude: str = DERIVED_EXCLUDE) -> float:
    """Unweighted mean of the per-event Δ without ``exclude`` (a derived value, not a gate statistic)."""
    vals = [v for k, v in per_event.items() if k != exclude]
    return sum(vals) / len(vals)


# ---------------------------------------------------------------------------------------------- figures
def fig1(results: Path, out: Path) -> None:
    rows = _macro(results)
    models = ["A_r34", "B", "A_noshift"]
    metrics = [("F1_any_damage", "F1 any damage"), ("F1_destroyed", "F1 destroyed"), ("mIoU_official", "mIoU (4 classes)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=False)
    w = 0.26
    for ax, (metric, title) in zip(axes, metrics):
        for i, m in enumerate(models):
            for j, split in enumerate(("test_iid", "ood_test")):
                mean, sd, n = _macro_value(rows, m, split, metric)
                ax.bar(j + (i - 1) * w, mean, w * 0.92, yerr=sd if n > 1 else None, capsize=2.5, color=COLORS[m],
                       alpha=1.0 if split == "test_iid" else 0.75, label=f"{m} (n={n})" if j == 0 else None)
                ax.text(j + (i - 1) * w, mean + (sd if n > 1 else 0) + 0.01, f"{mean:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks([0, 1], ["test_iid\n(seen events)", "ood_test\n(unseen events)"])
        ax.set_title(title)
        ax.set_ylim(0, max(ax.get_ylim()[1], 0.1) * 1.12)
    axes[0].set_ylabel("macro mean over events (last.pt)")
    axes[0].legend(loc="upper right", fontsize=7)
    c = _g0_comparison(results, "A_r34", "B", "ood_test", "F1_any_damage")
    fig.suptitle(f"G0 baseline on the leakage-free dmgcd split — A_r34 − B on ood_test: ΔF1_any_damage = {c['diff']:+.3f} "
                 f"(95% CI [{c['ci_low']:.3f}; {c['ci_high']:.3f}])", fontsize=9.5, y=1.03)
    fig.savefig(out / FIGURES[0], dpi=DPI)
    plt.close(fig)


def fig2(results: Path, out: Path) -> None:
    boot = _json(results / "g1" / "decision.json")["bootstrap"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.35]})
    items = [(s, m) for s in ("test_iid", "ood_test") for m in ("F1_any_damage", "F1_destroyed") if m in boot.get(s, {})]
    for k, (s, m) in enumerate(items):
        d = boot[s][m]
        y = len(items) - 1 - k
        ax_a.errorbar(d["diff"], y, xerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]], fmt="o", color=COLORS[s], capsize=3)
        ax_a.text(d["ci_high"] + 0.012, y, f"Δ={d['diff']:+.3f}  [{d['ci_low']:.3f}; {d['ci_high']:.3f}]  P(Δ>0)={d['frac_positive']:.2f}",
                  va="center", fontsize=7)
    ax_a.axvline(0, color="black", lw=0.8)
    ax_a.axvline(G1.min_delta, color="green", lw=1, ls="--", label=f"G1 min Δ = {G1.min_delta}")
    ax_a.set_yticks(range(len(items)), [f"{s}\n{m}" for s, m in reversed(items)])
    ax_a.set_xlabel("Δ = optical+SAR − optical-only (last.pt, seeds 0,1)")
    ax_a.set_xlim(min(-0.1, min(boot[s][m]["ci_low"] for s, m in items) - 0.02), max(boot[s][m]["ci_high"] for s, m in items) + 0.38)
    ax_a.set_title("A. Paired cluster bootstrap (by raw_id), 95% CI")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
    labels, vals, cols = [], [], []
    for s in ("test_iid", "ood_test"):
        for ev, v in sorted(boot[s]["F1_any_damage"]["per_event_diff"].items()):
            labels.append(f"{ev} ({'IID' if s == 'test_iid' else 'OOD'})")
            vals.append(v)
            cols.append(COLORS[s])
    ys = list(range(len(vals)))[::-1]
    ax_b.barh(ys, vals, color=cols, height=0.65)
    for y, v in zip(ys, vals):
        ax_b.text(v + (0.008 if v >= 0 else -0.008), y, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax_b.set_yticks(ys, labels, fontsize=7.5)
    ax_b.axvline(0, color="black", lw=0.8)
    derived = derived_iid_mean_without(boot["test_iid"]["F1_any_damage"]["per_event_diff"])
    ax_b.axvline(derived, color=COLORS["test_iid"], lw=1, ls=":")
    ax_b.text(0.98, 0.97, f"dotted line (derived, unweighted):\nmean Δ of IID events without\n{DERIVED_EXCLUDE} = {derived:+.3f}",
              transform=ax_b.transAxes, fontsize=7, color=COLORS["test_iid"], va="top", ha="right")
    ax_b.set_xlim(min(vals) - 0.08, max(vals) + 0.12)
    ax_b.set_ylim(-0.7, len(vals) + 0.4)
    ax_b.set_xlabel("ΔF1_any_damage per event (mean over seeds)")
    ax_b.set_title("B. Per-event Δ: the IID gain comes mostly from one event")
    fig.suptitle(f"G1: does post-event SAR help? decision {_json(results / 'g1' / 'decision.json')['decision']}", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out / FIGURES[1], dpi=DPI)
    plt.close(fig)


def fig3(results: Path, out: Path) -> None:
    data = _g2_metrics(results)
    metrics = [("IoU_background", "IoU\nbackground"), ("IoU_intact", "IoU\nintact"), ("IoU_damaged", "IoU\ndamaged"),
               ("IoU_destroyed", "IoU\ndestroyed"), ("mIoU_official", "mIoU\n(official)"), ("F1_loc", "F1_loc")]
    variants = list(data)
    palette = ["#1f77b4", "#aec7e8", "#2ca02c", "#98df8a"]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    w = 0.2
    for i, (v, col) in enumerate(zip(variants, palette)):
        xs = [k + (i - 1.5) * w for k in range(len(metrics))]
        ys = [data[v][m] for m, _ in metrics]
        ax.bar(xs, ys, w * 0.92, color=col, label=v, edgecolor="black" if v.endswith("last") else "none", linewidth=0.5)
        for x, y in zip(xs, ys):
            ax.text(x, y - 0.012, f"{y:.3f}", ha="center", va="top", fontsize=5.6, rotation=90, color="white" if i % 2 == 0 else "black")
    k_dmg = [m for m, _ in metrics].index("IoU_damaged")
    k_miou = [m for m, _ in metrics].index("mIoU_official")
    for k, thr, col, lab in ((k_dmg, G2.repair_iou_damaged, "red", f"REPAIR / STOP_I3 below {G2.repair_iou_damaged}"),
                             (k_dmg, G2.pass_iou_damaged, "green", f"PASS needs IoU_damaged ≥ {G2.pass_iou_damaged}"),
                             (k_miou, G2.pass_miou, "green", f"PASS needs mIoU ≥ {G2.pass_miou}")):
        ax.hlines(thr, k - 0.45, k + 0.45, colors=col, linestyles="--", lw=1.2, label=lab)
    ax.set_xticks(range(len(metrics)), [lab for _, lab in metrics])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("official BRIGHT test split (test_iid)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7)
    r0 = _json(results / "g2" / "decision_round0" / "decision.json")["decision"]
    r1 = _json(results / "g2" / "decision_round1" / "decision.json")["decision"]
    ax.set_title(f"G2: calibration on the official BRIGHT standard split — round 0 {r0}, round 1 {r1} (decision on last.pt)")
    fig.savefig(out / FIGURES[2], dpi=DPI)
    plt.close(fig)


def _box(ax: Any, x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=color, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=8.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.105, body, ha="center", va="top", fontsize=7, linespacing=1.35)


def _arrow(ax: Any, x0: float, y0: float, x1: float, y1: float, text: str = "") -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "lw": 1.1})
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.03, text, ha="center", va="bottom", fontsize=6.5, rotation=90)


def fig4(results: Path, out: Path) -> None:
    rows = _macro(results)
    a_iid, a_iid_sd, n_a = _macro_value(rows, "A_r34", "test_iid", "F1_any_damage")
    a_ood, a_ood_sd, _ = _macro_value(rows, "A_r34", "ood_test", "F1_any_damage")
    c = _g0_comparison(results, "A_r34", "B", "ood_test", "F1_any_damage")
    g1 = _json(results / "g1" / "decision.json")
    bi, bo = g1["bootstrap"]["test_iid"]["F1_any_damage"], g1["bootstrap"]["ood_test"]["F1_any_damage"]
    d0 = _json(results / "g2" / "decision_round0" / "decision.json")
    d1 = _json(results / "g2" / "decision_round1" / "decision.json")
    cov = _json(results / "g2" / "coverage.json")["per_split"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)
    bw, bh, y = 0.205, 0.62, 0.26
    xs = [0.02, 0.27, 0.52, 0.77]
    _box(ax, xs[0], y, bw, bh, "G0 baseline (dmgcd split)",
         f"A_r34 (n={n_a}), last.pt, F1_any_damage\n test_iid {a_iid:.3f} ± {a_iid_sd:.3f}\n ood_test {a_ood:.3f} ± {a_ood_sd:.3f}\n\n"
         f"A_r34 − B on ood_test\nΔ = {c['diff']:+.3f}, CI [{c['ci_low']:.3f}; {c['ci_high']:.3f}]\n→ model A_r34 kept", "#e8f1fb")
    _box(ax, xs[1], y, bw, bh, f"G1 SAR vs optical: {g1['decision']}",
         f"ΔF1_any_damage (SAR − optical)\n test_iid {bi['diff']:+.3f} [{bi['ci_low']:.3f}; {bi['ci_high']:.3f}]\n"
         f" ood_test {bo['diff']:+.3f} [{bo['ci_low']:.3f}; {bo['ci_high']:.3f}]\n\nrule: Δ ≥ {G1.min_delta} and CI > 0\non ≥ 1 split (here test_iid only)",
         "#e6f4e6")
    _box(ax, xs[2], y, bw, bh, f"G2 round 0: {d0['decision']}",
         "official BRIGHT split, coverage\n" +", ".join(f"{s} {v['coverage']:.0%}" for s, v in cov.items()) +
         f"\n\nIoU_damaged {d0['metrics']['IoU_damaged']:.3f}\nmIoU {d0['metrics']['mIoU_official']:.3f}\n"
         f"PASS: IoU_dmg ≥ {G2.pass_iou_damaged}, mIoU ≥ {G2.pass_miou}\nREPAIR: IoU_dmg < {G2.repair_iou_damaged}", "#fff4e0")
    _box(ax, xs[3], y, bw, bh, f"G2 round 1: {d1['decision']}",
         f"single diagnostic round\n(SAR augmentation off)\n\nIoU_damaged {d1['metrics']['IoU_damaged']:.3f}\nmIoU {d1['metrics']['mIoU_official']:.3f}\n\n"
         f"still < {G2.repair_iou_damaged} → stop building\nthe own pipeline (G3 not allowed)", "#fde2e2")
    for a, b, t in ((0, 1, "A_r34"), (1, 2, "PASS"), (2, 3, "REPAIR")):
        _arrow(ax, xs[a] + bw + 0.004, y + bh / 2, xs[b] - 0.004, y + bh / 2, t)
    ax.text(0.5, 0.15, "Outcome: report the gap (damaged class) or repeat G1 on the official BRIGHT / ChangeMamba code. "
            "DamageLoss weights and pre/post normalisation were not reviewed by hand.", ha="center", fontsize=7.5, style="italic")
    ax.set_title("Pre-registered research gates (protocol 1.0) and their outcomes", fontsize=10)
    fig.savefig(out / FIGURES[3], dpi=DPI)
    plt.close(fig)


def generate(results: Path, out: Path) -> list[Path]:
    """Write the four figures into ``out``; returns their paths."""
    _style()
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f(results, out)
        log.info("wrote %s", f.__name__)
    return [out / name for name in FIGURES]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=REPO / "results")
    p.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for path in generate(args.results, args.out):
        log.info("%s (%d bytes)", path, path.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
