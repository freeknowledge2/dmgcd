"""Shared contract between the X00 report (producer: ``tools/kaggle/v2/x00_gpu.py``) and the campaign planner
(consumer: ``tools/research_v2/plan_steps_v2.py``), and the equal-compute step computation both use (AUD-01, AUD-02).

The producer builds every per-model smoke record with :func:`smoke_record` from the trainer's ``budget_log.jsonl``
rows; the consumer accepts only a summary that passes :func:`validate_summary`. A measurement the plan needs that is
missing raises :class:`~dmgcd.errors.DataIntegrityError`; it is never replaced by zero.

Cost model of one campaign run of model m with N steps (all in wall seconds of the 2x T4 session):

* start-up = ``CONTAINER_STARTUP_S`` (container + setup cell; not measurable from inside the script, ESTIMATED) +
  ``OVERHEAD_MARGIN`` x the longest measured process start (model build, data-lock verification) of the X00 smoke;
* training = N x 16 / s_plan, with s_plan = ``THROUGHPUT_MARGIN`` x the slowest steady smoke window;
* evaluations = k full fold-A passes (the last one is the final evaluation of last.pt), each costing
  ``OVERHEAD_MARGIN`` x max over measurements of (eval_s / n_tiles) x n_fold_A. Scaling the whole measured time with
  the number of tiles also scales its fixed part (process-group set-up, loader start), so it is an upper bound;
* checkpoints = (k + ceil(4 x wall hours) + 1) saves x ``OVERHEAD_MARGIN`` x the longest measured save.

Every arm gets the same number k of evaluations at the same fractions of the common training time G (per-arm cadence
C_m = ceil(N_m / k), so evaluation points are equal-compute points, regime A). k is the largest of 4, 3, 2, 1 for which
the evaluations take at most ``MAX_EVAL_FRACTION`` of every arm's run; k = 1 (final evaluation only) is always allowed.
With k fixed the predicted wall time is linear in G, so G is computed in closed form (the largest G with predicted wall
time <= quota / billing for EVERY arm), the step counts are rounded down and the result is re-checked; an infeasible
budget raises instead of returning a plan that overruns.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from dmgcd.errors import ConfigMismatchError, DataIntegrityError

__all__ = ["SCHEMA", "MODELS", "smoke_record", "validate_summary", "equal_compute_plan"]

SCHEMA = "dmgcd.x00_summary/2"
MODELS = ("bright_unet", "dual_r34_unet", "damageformer")
GLOBAL_BATCH = 16
CONTAINER_STARTUP_S = 540.0  # 0.15 h: container start + setup cell (ESTIMATED, not measurable from the script)
OVERHEAD_MARGIN = 1.25  # evaluation, checkpoint and process-start measurements come from short smoke runs
THROUGHPUT_MARGIN = 0.95  # applied to the slowest steady window
MIN_STEPS = 50  # fewer optimizer steps than this per arm is not a training run
MAX_EVAL_FRACTION = 0.20
EVAL_COUNTS = (4, 3, 2, 1)


def smoke_record(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-model smoke record from the trainer's budget-log rows (producer side of the contract).

    The first ``train_window`` after every ``session_start`` holds cuDNN autotuning and allocator warm-up and is
    excluded from the steady-state throughput.
    """
    windows = [r for r in rows if r.get("event") == "train_window"]
    steady, after_start = [], False
    for r in rows:
        if r.get("event") == "session_start":
            after_start = True
        elif r.get("event") == "train_window":
            if not after_start:
                steady.append(r)
            after_start = False
    ckpts = [r for r in rows if r.get("event") == "checkpoint"]
    evals = [r for r in rows if r.get("event") == "eval"]
    return {
        "samples_per_s_global_steady": [round(float(w["samples_per_s_global"]), 3) for w in steady],
        "warmup_windows_excluded": len(windows) - len(steady),
        "data_wait_frac_steady": [round(float(w["data_wait_frac"]), 4) for w in steady],
        "peak_vram_alloc_gb": max((w.get("peak_vram_alloc_gb") or 0) for w in windows) if windows else None,
        "peak_vram_reserved_gb": max((w.get("peak_vram_reserved_gb") or 0) for w in windows) if windows else None,
        "grad_scale": [w.get("grad_scale") for w in windows],
        "grad_scale_drops": sum(int(w.get("grad_scale_drops", 0)) for w in windows),
        "checkpoint_save_s": [c["save_s"] for c in ckpts if c.get("save_s") is not None],
        "checkpoint_bytes": max((c.get("bytes") or 0) for c in ckpts) if ckpts else None,
        "validation": [{"eval_s": e["eval_s"], "n_tiles": e["n_val_tiles"]} for e in evals
                       if e.get("eval_s") is not None and e.get("n_val_tiles")],
        "session_starts_wall_s": [r["session_wall_s"] for r in rows if r.get("event") == "session_start" and r.get("session_wall_s") is not None],
        "counters_last": {k: windows[-1].get(k) for k in ("attempted_steps", "optimizer_updates", "skipped_nonfinite_loss",
                                                          "amp_overflow_skips", "samples_consumed")} if windows else None,
    }


def validate_summary(summary: Mapping[str, Any]) -> None:
    """Consumer-side check of an X00 summary.

    Raises:
        DataIntegrityError: wrong schema, missing fold sizes, or a model without the measurements the plan needs.
    """
    if summary.get("schema") != SCHEMA:
        raise DataIntegrityError(f"X00 summary schema {summary.get('schema')!r} != {SCHEMA!r}", context={})
    tiles = summary.get("fold_tiles") or {}
    if not tiles.get("A") or not tiles.get("T"):
        raise DataIntegrityError("X00 summary lacks fold_tiles (T and A tile counts)", context={"fold_tiles": tiles})
    for m in MODELS:
        r = (summary.get("per_model") or {}).get(m) or {}
        sm = r.get("smoke") or {}
        missing = [k for k, ok in (("micro_batch", r.get("micro_batch")), ("steady throughput", sm.get("samples_per_s_global_steady")),
                                   ("validation", sm.get("validation")), ("checkpoint_save_s", sm.get("checkpoint_save_s")),
                                   ("session_starts_wall_s", sm.get("session_starts_wall_s"))) if not ok]
        if missing:
            raise DataIntegrityError(f"X00 has no {', '.join(missing)} for {m}; a missing measurement is never taken as zero",
                                     context={"model": m, "missing": missing})


def _costs(summary: Mapping[str, Any], startup_s: float = CONTAINER_STARTUP_S) -> dict[str, dict[str, float]]:
    n_a = int(summary["fold_tiles"]["A"])
    out = {}
    for m in MODELS:
        sm = summary["per_model"][m]["smoke"]
        per_tile = max(float(v["eval_s"]) / int(v["n_tiles"]) for v in sm["validation"])
        out[m] = {"samples_per_s_median": sorted(sm["samples_per_s_global_steady"])[len(sm["samples_per_s_global_steady"]) // 2],
                  "samples_per_s_plan": THROUGHPUT_MARGIN * min(sm["samples_per_s_global_steady"]),
                  "eval_full_fold_A_s": OVERHEAD_MARGIN * per_tile * n_a, "eval_s_per_tile_measured": per_tile,
                  "ckpt_s": OVERHEAD_MARGIN * max(sm["checkpoint_save_s"]),
                  "startup_s": startup_s + OVERHEAD_MARGIN * max(sm["session_starts_wall_s"])}
    return out


def _wall_s(c: Mapping[str, float], steps: int, n_evals: int, wall_limit_s: float) -> float:
    n_ckpt = n_evals + math.ceil(4 * wall_limit_s / 3600) + 1
    return c["startup_s"] + steps * GLOBAL_BATCH / c["samples_per_s_plan"] + n_evals * c["eval_full_fold_A_s"] + n_ckpt * c["ckpt_s"]


def equal_compute_plan(summary: Mapping[str, Any], quota_per_run_h: float, billing: float,
                       startup_s: float = CONTAINER_STARTUP_S) -> dict[str, Any]:
    """Equal training time G for every model within ``quota_per_run_h`` at ``billing`` (see module docstring).

    ``startup_s`` is the container start outside the script: ``CONTAINER_STARTUP_S`` on Kaggle; on Modal (A5) the value
    measured by X00 (client-side wall time of the call minus the in-container elapsed time).

    Raises:
        DataIntegrityError: the summary fails :func:`validate_summary`.
        ConfigMismatchError: non-positive inputs, or no plan leaves every arm ``MIN_STEPS`` steps within the budget.
    """
    validate_summary(summary)
    if quota_per_run_h <= 0 or billing < 1.0:
        raise ConfigMismatchError(f"quota_per_run_h {quota_per_run_h} must be > 0 and billing {billing} >= 1", context={})
    wall = quota_per_run_h / billing * 3600.0
    if startup_s < 0:
        raise ConfigMismatchError(f"startup_s {startup_s} must be >= 0", context={})
    costs = _costs(summary, startup_s)
    n_evals = next((k for k in EVAL_COUNTS if all(k * c["eval_full_fold_A_s"] <= MAX_EVAL_FRACTION * wall for c in costs.values())), 1)
    # training seconds left per arm once start-up, evaluations and checkpoints are paid; G is the smallest of them
    g = min(wall - _wall_s(c, 0, n_evals, wall) for c in costs.values())
    n = {m: int(g * c["samples_per_s_plan"] / GLOBAL_BATCH) for m, c in costs.items()}
    walls = {m: _wall_s(c, n[m], n_evals, wall) for m, c in costs.items()}
    if g <= 0 or min(n.values()) < MIN_STEPS or max(walls.values()) > wall:
        raise ConfigMismatchError(f"{quota_per_run_h} quota h at billing x{billing} leaves too little training: G {g:.0f} s, steps {n}, "
                                  f"{n_evals} evaluation(s) of the full fold A", context={"steps": n, "n_evals": n_evals})
    models = {}
    for m, c in costs.items():
        models[m] = {**{k: round(v, 4) for k, v in c.items()}, "max_steps": n[m], "eval_every_steps": math.ceil(n[m] / n_evals),
                     "n_evals_incl_final": n_evals, "samples": n[m] * GLOBAL_BATCH,
                     "epochs_of_fold_T": round(n[m] * GLOBAL_BATCH / int(summary["fold_tiles"]["T"]), 3),
                     "predicted_wall_h": round(walls[m] / 3600, 4), "predicted_quota_h": round(walls[m] / 3600 * billing, 4),
                     "micro_batch": summary["per_model"][m]["micro_batch"],
                     "grad_checkpoint": bool(summary["per_model"][m].get("grad_checkpoint"))}
    return {"schema": SCHEMA, "quota_per_run_h": quota_per_run_h, "billing_mult": billing, "wall_h_per_run": round(wall / 3600, 4),
            "train_h_equal_G": round(g / 3600, 4), "n_evals_incl_final": n_evals, "global_batch": GLOBAL_BATCH,
            "margins": {"container_startup_s": startup_s, "overhead": OVERHEAD_MARGIN, "throughput": THROUGHPUT_MARGIN,
                        "max_eval_fraction": MAX_EVAL_FRACTION},
            "models": models}
