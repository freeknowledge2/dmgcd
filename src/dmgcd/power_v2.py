"""Power, MDE and decision-rule simulations for research protocol 2.0 (Phase 01, task P01-1). NumPy/SciPy only.

Model of an H1/H2 comparison between configurations X and Y on a fold of ``E`` decision events, ``n`` seeds each:

* a *seed* is one full training run evaluated on all events; its deviation is shared across events (correlated),
  so the replication unit for inference conditional on the fold's events is the per-seed macro value
  ``M_{m,s} = mean_e y_{m,s,e}`` with between-seed SD ``sigma_macro`` (estimated from 1.x, see
  :func:`estimate_components`);
* the true event effect is ``delta_e = delta + u_e`` with ``u_e ~ N(0, tau^2)`` (between-event heterogeneity);
* scene sampling inside the events adds paired noise of SD ``scene_sd`` to the observed difference.

Two inference targets are kept apart:

* **conditional** (the realised fold-B events are fixed; target = their mean effect): Welch interval on the per-seed
  macro values, or the hierarchical seed bootstrap of protocol v1.1 (whose coverage at small ``n`` is checked here);
* **unconditional** (events as a sample of disasters; target = ``delta``): one-sample t on the per-event differences,
  ``df = E - 1``. With 3-4 events this has very little power; it is reported, never used as a gate on its own.

All intervals are frequentist confidence intervals; the share of bootstrap resamples with a positive difference is
*not* a Bayesian posterior probability and is never reported as one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from dmgcd.errors import DataIntegrityError

__all__ = [
    "OUTCOMES",
    "classify_outcome",
    "ef1dd_from_iou_table",
    "estimate_components",
    "welch_interval",
    "SimSpec",
    "simulate_conditional",
    "simulate_unconditional",
    "simulate_inconclusive_rule",
    "calibrate_two_look_boundary",
    "simulate_two_look",
    "mde_from_curve",
]

# Exhaustive outcome map of a two-sided 95% CI [L, U] of delta against the non-inferiority margin -m (m > 0),
# zero and the SESOI s (s > 0). Checked in this order; the last rule catches everything else, so there is no gap.
OUTCOMES = (
    ("SUPERIOR_RELEVANT", "L >= s: the whole CI at or above the SESOI"),
    ("SUPERIOR_UNCERTAIN_RELEVANCE", "0 < L < s <= U: better than Y, relevance not established"),
    ("SUPERIOR_TRIVIAL", "0 < L and U < s: better than Y but by less than the SESOI"),
    ("INFERIOR", "U < 0: the whole CI below zero"),
    ("EQUIVALENT_NO_RELEVANT_GAIN", "-m < L <= 0 <= U < s: non-inferior, no relevant gain"),
    ("INCONCLUSIVE", "L <= 0 <= U and (U >= s or L <= -m): the data cannot separate the hypotheses"),
)


def classify_outcome(lower: float, upper: float, *, sesoi: float, ni_margin: float) -> str:
    """Outcome category of a CI ``[lower, upper]`` for delta = X - Y (see :data:`OUTCOMES`).

    Raises:
        DataIntegrityError: non-finite bounds, ``lower > upper`` or non-positive SESOI/margin.
    """
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        raise DataIntegrityError(f"invalid CI [{lower}, {upper}]", context={"lower": lower, "upper": upper})
    if sesoi <= 0 or ni_margin <= 0:
        raise DataIntegrityError(f"sesoi and ni_margin must be > 0, got {sesoi}, {ni_margin}", context={})
    if lower >= sesoi:
        return "SUPERIOR_RELEVANT"
    if lower > 0:
        return "SUPERIOR_UNCERTAIN_RELEVANCE" if upper >= sesoi else "SUPERIOR_TRIVIAL"
    if upper < 0:
        return "INFERIOR"
    if lower > -ni_margin and upper < sesoi:
        return "EQUIVALENT_NO_RELEVANT_GAIN"
    return "INCONCLUSIVE"


def ef1dd_from_iou_table(df: pd.DataFrame, *, min_support_px: float = 10_000.0) -> pd.DataFrame:
    """Add ``eF1_DD`` to a 1.x per-event table that has ``IoU_damaged``, ``IoU_destroyed`` and GT pixel counts.

    Uses the exact identity F1 = 2 IoU / (1 + IoU) on all valid pixels (1.x IoU are the official all-pixel IoU).
    Support is a **pixel proxy** (1.x tables have no component counts); protocol 2.0 counts components.

    Raises:
        DataIntegrityError: missing columns.
    """
    need = ["IoU_damaged", "IoU_destroyed", "px_gt_damaged", "px_gt_destroyed"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise DataIntegrityError(f"per-event table lacks columns {miss}", context={"missing": miss})
    out = df.copy()
    f_d = 2 * out["IoU_damaged"] / (1 + out["IoU_damaged"])
    f_x = 2 * out["IoU_destroyed"] / (1 + out["IoU_destroyed"])
    sd = out["px_gt_damaged"] >= min_support_px
    sx = out["px_gt_destroyed"] >= min_support_px
    vals = np.where(sd & sx, (f_d + f_x) / 2, np.where(sd, f_d, np.where(sx, f_x, np.nan)))
    out["F1_damaged_all"] = f_d
    out["F1_destroyed_all"] = f_x
    out["eF1_DD"] = vals
    return out


def estimate_components(df: pd.DataFrame, model_x: str, model_y: str, *, metric: str = "eF1_DD",
                        split: str | Sequence[str] | None = None, checkpoint: str = "last") -> dict[str, Any]:
    """Variance components of an X-vs-Y comparison from a per-event, per-run table (columns model, run, event, ...).

    Returns per-seed macro values, their SDs (``sigma_macro_x/y``), per-event differences, the pooled within-event
    seed SD, the method-of-moments between-event SD of the effect ``tau`` (truncated at 0) and the mean correlation
    of seed deviations across events. Events where the metric is undefined for any run are dropped (listed).

    Raises:
        DataIntegrityError: missing models, fewer than 2 runs per model or no common event.
    """
    d = df[df["checkpoint"] == checkpoint] if "checkpoint" in df.columns else df
    if split is not None:
        d = d[d["split"].isin([split] if isinstance(split, str) else list(split))]
    d = d[d["model"].isin([model_x, model_y])]
    piv = d.pivot_table(index="event", columns="run", values=metric, aggfunc="first")
    dropped = sorted(piv.index[piv.isna().any(axis=1)].tolist())
    piv = piv.dropna()
    runs = d.drop_duplicates("run").set_index("run")["model"]
    rx = [r for r in piv.columns if runs.get(r) == model_x]
    ry = [r for r in piv.columns if runs.get(r) == model_y]
    if len(rx) < 2 or len(ry) < 2 or piv.empty:
        raise DataIntegrityError(f"need >= 2 runs per model and a common event: {model_x}={len(rx)}, {model_y}={len(ry)}, events={len(piv)}",
                                 context={"runs_x": rx, "runs_y": ry})
    mx = piv[rx].mean(axis=0)
    my = piv[ry].mean(axis=0)
    de = piv[rx].mean(axis=1) - piv[ry].mean(axis=1)
    vx = piv[rx].var(axis=1, ddof=1)
    vy = piv[ry].var(axis=1, ddof=1)
    tau2 = float(de.var(ddof=1) - (vx / len(rx) + vy / len(ry)).mean()) if len(de) > 1 else math.nan
    dev = pd.concat([piv[rx].sub(piv[rx].mean(axis=1), axis=0), piv[ry].sub(piv[ry].mean(axis=1), axis=0)], axis=1)
    sd_rows = dev.std(axis=1, ddof=1)
    keep = sd_rows > 0
    rho = math.nan
    if keep.sum() > 1:
        cmat = np.corrcoef(dev[keep].to_numpy())
        iu = np.triu_indices(int(keep.sum()), 1)
        rho = float(np.mean(cmat[iu]))
    return {
        "metric": metric, "checkpoint": checkpoint, "split": split, "model_x": model_x, "model_y": model_y,
        "events": piv.index.tolist(), "events_dropped_undefined": dropped,
        "macro_per_seed_x": {k: float(v) for k, v in mx.items()}, "macro_per_seed_y": {k: float(v) for k, v in my.items()},
        "sigma_macro_x": float(mx.std(ddof=1)), "sigma_macro_y": float(my.std(ddof=1)),
        "delta_macro": float(mx.mean() - my.mean()),
        "delta_per_event": {k: float(v) for k, v in de.items()},
        "pooled_within_event_seed_sd": float(np.sqrt(((vx + vy) / 2).mean())),
        "tau": float(np.sqrt(max(tau2, 0.0))) if not math.isnan(tau2) else math.nan,
        "tau2_raw": tau2,
        "rho_seed_across_events": rho,
        "n_runs_x": len(rx), "n_runs_y": len(ry),
    }


def welch_interval(mx: np.ndarray, my: np.ndarray, *, alpha: float = 0.05, extra_var: float | np.ndarray = 0.0
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Welch CI of mean(X) - mean(Y) along the last axis (per-seed values); ``extra_var`` adds a known variance.

    Returns ``(estimate, lower, upper)``.
    """
    mx = np.asarray(mx, dtype=np.float64)
    my = np.asarray(my, dtype=np.float64)
    nx, ny = mx.shape[-1], my.shape[-1]
    vx = mx.var(axis=-1, ddof=1) / nx
    vy = my.var(axis=-1, ddof=1) / ny
    se2 = vx + vy + extra_var
    with np.errstate(divide="ignore", invalid="ignore"):
        df = se2 ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1) + 1e-300)
    df = np.clip(df, 1.0, None)
    t = stats.t.ppf(1 - alpha / 2, df)
    est = mx.mean(axis=-1) - my.mean(axis=-1)
    half = t * np.sqrt(se2)
    return est, est - half, est + half


@dataclass(frozen=True)
class SimSpec:
    """One simulation scenario (all values on the eF1-DD scale, 0..1)."""

    delta: float
    n_seeds: int
    sigma_macro: float
    n_events: int = 3
    tau: float = 0.0
    sigma_event_seed: float = 0.04
    scene_sd: float = 0.0
    alpha: float = 0.05

    def check(self) -> None:
        """Raise DataIntegrityError on impossible values."""
        if self.n_seeds < 2 or self.n_events < 2:
            raise DataIntegrityError(f"need n_seeds >= 2 and n_events >= 2, got {self.n_seeds}, {self.n_events}", context={})
        if min(self.sigma_macro, self.tau, self.sigma_event_seed, self.scene_sd) < 0:
            raise DataIntegrityError("standard deviations must be >= 0", context={})


def _boot_interval(mx: np.ndarray, my: np.ndarray, rng: np.random.Generator, n_boot: int, alpha: float,
                   scene_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentile CI of the hierarchical seed bootstrap (seeds resampled per model; scene noise added per resample)."""
    r, nx = mx.shape
    ny = my.shape[1]
    ix = rng.integers(0, nx, size=(r, n_boot, nx))
    iy = rng.integers(0, ny, size=(r, n_boot, ny))
    bx = np.take_along_axis(np.broadcast_to(mx[:, None, :], (r, n_boot, nx)), ix, axis=2).mean(axis=2)
    by = np.take_along_axis(np.broadcast_to(my[:, None, :], (r, n_boot, ny)), iy, axis=2).mean(axis=2)
    diff = bx - by
    if scene_sd > 0:
        diff = diff + rng.normal(0.0, scene_sd, size=diff.shape)
    lo = np.quantile(diff, alpha / 2, axis=1)
    hi = np.quantile(diff, 1 - alpha / 2, axis=1)
    return lo, hi


def simulate_conditional(spec: SimSpec, *, n_rep: int = 20_000, method: str = "welch", n_boot: int = 400,
                         sesoi: float = 0.03, ni_margin: float = 0.02, seed: int = 0) -> dict[str, Any]:
    """Conditional inference on the fold's events: power (P[L > 0]), CI coverage and the outcome distribution.

    ``method``: ``"welch"`` (t interval on per-seed macro values, scene variance assumed known) or ``"bootstrap"``
    (hierarchical seed bootstrap, percentile; ``n_rep`` is capped at 2000 for cost).
    """
    spec.check()
    rng = np.random.default_rng(seed)
    if method == "bootstrap":
        n_rep = min(n_rep, 2000)
    true = spec.delta
    mx = rng.normal(true, spec.sigma_macro, size=(n_rep, spec.n_seeds))
    my = rng.normal(0.0, spec.sigma_macro, size=(n_rep, spec.n_seeds))
    scene = rng.normal(0.0, spec.scene_sd, size=n_rep) if spec.scene_sd > 0 else np.zeros(n_rep)
    if method == "welch":
        est, lo, hi = welch_interval(mx, my, alpha=spec.alpha, extra_var=spec.scene_sd ** 2)
        lo, hi, est = lo + scene, hi + scene, est + scene
    elif method == "bootstrap":
        lo, hi = _boot_interval(mx, my, rng, n_boot, spec.alpha, spec.scene_sd)
        lo, hi = lo + scene, hi + scene
        est = mx.mean(axis=1) - my.mean(axis=1) + scene
    else:
        raise DataIntegrityError(f"unknown method {method!r}, expected 'welch' or 'bootstrap'", context={})
    outcomes = pd.Series([classify_outcome(a, b, sesoi=sesoi, ni_margin=ni_margin) for a, b in zip(lo, hi)])
    return {
        "spec": spec.__dict__, "method": method, "n_rep": int(n_rep),
        "power_L_gt_0": float(np.mean(lo > 0)),
        "coverage": float(np.mean((lo <= true) & (hi >= true))),
        "mean_ci_width": float(np.mean(hi - lo)),
        "p_point_ge_sesoi_and_L_gt_0": float(np.mean((lo > 0) & (est >= sesoi))),
        "outcomes": outcomes.value_counts(normalize=True).round(4).to_dict(),
    }


def simulate_unconditional(spec: SimSpec, *, n_rep: int = 20_000, seed: int = 0) -> dict[str, Any]:
    """Events as a random sample: one-sample t over per-event differences (df = E - 1) and the majority rule."""
    spec.check()
    rng = np.random.default_rng(seed)
    e, n = spec.n_events, spec.n_seeds
    u = rng.normal(0.0, spec.tau, size=(n_rep, e))
    noise = rng.normal(0.0, math.sqrt(2.0 / n) * spec.sigma_event_seed, size=(n_rep, e))
    scene = rng.normal(0.0, spec.scene_sd, size=(n_rep, e)) if spec.scene_sd > 0 else 0.0
    de = spec.delta + u + noise + scene
    m = de.mean(axis=1)
    s = de.std(axis=1, ddof=1)
    tcrit = stats.t.ppf(1 - spec.alpha / 2, e - 1)
    lo = m - tcrit * s / math.sqrt(e)
    hi = m + tcrit * s / math.sqrt(e)
    majority = (de > 0).sum(axis=1) > e / 2
    return {
        "spec": spec.__dict__, "n_rep": int(n_rep),
        "power_L_gt_0": float(np.mean(lo > 0)),
        "coverage": float(np.mean((lo <= spec.delta) & (hi >= spec.delta))),
        "mean_ci_width": float(np.mean(hi - lo)),
        "p_majority_events_positive": float(np.mean(majority)),
    }


def simulate_inconclusive_rule(spec: SimSpec, *, threshold: float, n_rep: int = 20_000, require_point: bool = True,
                               seed: int = 0) -> dict[str, Any]:
    """Protocol v1.1 rule with one optional extra seed, compared with fixed-n tests at ``n`` and ``n + 1`` seeds.

    v1.1: PASS if L > 0 (and, if ``require_point``, estimate >= threshold); INCONCLUSIVE if not PASS and estimate >=
    threshold / 2 -> one more seed per configuration and the same test again (second failure = FAIL).
    At ``delta = 0`` the PASS rate is the type I error of the procedure.
    """
    spec.check()
    rng = np.random.default_rng(seed)
    n = spec.n_seeds
    mx = rng.normal(spec.delta, spec.sigma_macro, size=(n_rep, n + 1))
    my = rng.normal(0.0, spec.sigma_macro, size=(n_rep, n + 1))

    def _pass(k: int) -> tuple[np.ndarray, np.ndarray]:
        est, lo, _ = welch_interval(mx[:, :k], my[:, :k], alpha=spec.alpha, extra_var=spec.scene_sd ** 2)
        ok = lo > 0
        if require_point:
            ok &= est >= threshold
        return ok, est

    p1, est1 = _pass(n)
    inconclusive = ~p1 & (est1 >= threshold / 2)
    p2, _ = _pass(n + 1)
    seq = p1 | (inconclusive & p2)
    return {
        "spec": spec.__dict__, "threshold": threshold, "require_point": require_point, "n_rep": int(n_rep),
        "p_pass_sequential": float(seq.mean()),
        "p_pass_fixed_n": float(p1.mean()),
        "p_pass_fixed_n_plus_1": float(p2.mean()),
        "p_inconclusive_first_look": float(inconclusive.mean()),
        "expected_seeds_per_config": float(n + inconclusive.mean()),
    }


def _t_stat(mx: np.ndarray, my: np.ndarray, extra_var: float) -> np.ndarray:
    se = np.sqrt(mx.var(axis=-1, ddof=1) / mx.shape[-1] + my.var(axis=-1, ddof=1) / my.shape[-1] + extra_var)
    return (mx.mean(axis=-1) - my.mean(axis=-1)) / se


def calibrate_two_look_boundary(n1: int, n2: int, *, sigma_macro: float, scene_sd: float = 0.0,
                                alpha_one_sided: float = 0.025, n_rep: int = 200_000, seed: int = 0) -> float:
    """Pocock-type common critical value ``c`` for Welch t at ``n1`` and ``n2`` seeds, calibrated by Monte Carlo
    under delta = 0 so that P(T1 > c or T2 > c) = ``alpha_one_sided``."""
    if not 2 <= n1 < n2:
        raise DataIntegrityError(f"need 2 <= n1 < n2, got {n1}, {n2}", context={})
    rng = np.random.default_rng(seed)
    mx = rng.normal(0.0, sigma_macro, size=(n_rep, n2))
    my = rng.normal(0.0, sigma_macro, size=(n_rep, n2))
    t1 = _t_stat(mx[:, :n1], my[:, :n1], scene_sd ** 2)
    t2 = _t_stat(mx, my, scene_sd ** 2)
    tmax = np.maximum(t1, t2)
    return float(np.quantile(tmax, 1 - alpha_one_sided))


def simulate_two_look(spec: SimSpec, n2: int, crit: float, *, n_rep: int = 50_000, seed: int = 1) -> dict[str, Any]:
    """Rejection rate and expected seeds of the two-look design (stop for success at look 1 if T1 > crit)."""
    spec.check()
    rng = np.random.default_rng(seed)
    n1 = spec.n_seeds
    mx = rng.normal(spec.delta, spec.sigma_macro, size=(n_rep, n2))
    my = rng.normal(0.0, spec.sigma_macro, size=(n_rep, n2))
    t1 = _t_stat(mx[:, :n1], my[:, :n1], spec.scene_sd ** 2)
    t2 = _t_stat(mx, my, spec.scene_sd ** 2)
    stop1 = t1 > crit
    rej = stop1 | (t2 > crit)
    return {"spec": spec.__dict__, "n2": n2, "crit": crit, "p_reject": float(rej.mean()),
            "expected_seeds_per_config": float(n1 + (n2 - n1) * (1 - stop1.mean()))}


def mde_from_curve(deltas: Sequence[float], power: Sequence[float], *, target: float = 0.8) -> float:
    """Smallest delta whose power reaches ``target`` by linear interpolation on a monotone grid; inf if never."""
    d = np.asarray(deltas, dtype=np.float64)
    p = np.asarray(power, dtype=np.float64)
    above = np.nonzero(p >= target)[0]
    if above.size == 0:
        return math.inf
    i = int(above[0])
    if i == 0:
        return float(d[0])
    return float(d[i - 1] + (target - p[i - 1]) * (d[i] - d[i - 1]) / (p[i] - p[i - 1]))


def summarise_components(components: Mapping[str, Any]) -> str:
    """One-line human readable summary of :func:`estimate_components` output."""
    return (f"{components['model_x']} vs {components['model_y']} on {len(components['events'])} events: "
            f"delta_macro={components['delta_macro']:.4f}, sigma_macro_x={components['sigma_macro_x']:.4f}, "
            f"sigma_macro_y={components['sigma_macro_y']:.4f}, tau={components['tau']:.4f}, "
            f"within-event seed SD={components['pooled_within_event_seed_sd']:.4f}")


GUARD_RULES = ("ni_lower_bound", "point_estimate", "harm_upper_bound")


def simulate_joint_pass(spec: SimSpec, *, n_guards: int, guard_sigma: float, guard_rule: str, sesoi: float = 0.03,
                        ni_margin: float = 0.02, guard_delta: float = 0.0, n_rep: int = 50_000, seed: int = 0) -> dict[str, Any]:
    """Power of the full H1 PASS rule: primary outcome SUPERIOR_RELEVANT or SUPERIOR_UNCERTAIN_RELEVANCE (L > 0)
    and every guard passing. Guards are independent, with per-seed SD ``guard_sigma`` and true change ``guard_delta``.

    Guard rules (a guard *fails* when):
    ``ni_lower_bound``: lower 95% bound of the guard difference <= -margin (non-inferiority must be shown);
    ``point_estimate``: guard point estimate < -margin;
    ``harm_upper_bound``: upper 95% bound < -margin (harm larger than the margin is demonstrated).
    """
    spec.check()
    if guard_rule not in GUARD_RULES:
        raise DataIntegrityError(f"guard_rule must be one of {GUARD_RULES}, got {guard_rule!r}", context={})
    rng = np.random.default_rng(seed)
    n = spec.n_seeds
    mx = rng.normal(spec.delta, spec.sigma_macro, size=(n_rep, n))
    my = rng.normal(0.0, spec.sigma_macro, size=(n_rep, n))
    _, lo, _ = welch_interval(mx, my, alpha=spec.alpha)
    ok = lo > 0
    for _ in range(n_guards):
        gx = rng.normal(guard_delta, guard_sigma, size=(n_rep, n))
        gy = rng.normal(0.0, guard_sigma, size=(n_rep, n))
        est, glo, ghi = welch_interval(gx, gy, alpha=spec.alpha)
        if guard_rule == "ni_lower_bound":
            ok &= glo > -ni_margin
        elif guard_rule == "point_estimate":
            ok &= est >= -ni_margin
        else:
            ok &= ghi >= -ni_margin
    return {"spec": spec.__dict__, "n_guards": n_guards, "guard_sigma": guard_sigma, "guard_rule": guard_rule,
            "guard_delta": guard_delta, "p_pass": float(ok.mean())}
