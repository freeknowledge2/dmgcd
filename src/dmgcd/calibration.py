"""Stage 5 calibration: ECE / MCE / Brier / NLL of both heads and temperature scaling fitted on val_iid.

``python -m dmgcd.calibration --run-dir <dir> --fit-split val_iid --eval-splits test_iid,ood_test
[--checkpoint best|last] --out calibration``

* Fit sample (``--fit-split``, never ``ood_test`` / ``ood_ext`` -> ConfigMismatchError 6: calibrating on OOD
  would bias the OOD result): a uniform reservoir sample (seed 0, random keys, the smallest ``capacity``
  keep their place) of at most 2 000 000 GT building pixels (FP32 damage logits + class 1..3) and at most
  2 000 000 valid pixels (localisation logit + binary building target).
* ``T_dmg`` and ``T_loc``: ``log T`` optimised by LBFGS (``max_iter`` 100, strong Wolfe) minimising the NLL
  (cross-entropy / binary cross-entropy of ``logits / T``). ``T`` outside ``[0.05, 20]`` -> QualityGateError
  (8, "patologiczna kalibracja"). Result: ``<out>/<run>/temperature.json`` (input of ``dmgcd.eval
  --temperature``).
* Streaming, per split (fit split + eval splits), before and after ``T``:
  damage head on GT building pixels (softmax over the 3 damage classes, target = GT class): ECE (15 equal
  bins of the top-1 confidence), MCE, Brier (multi-class), NLL; localisation head on valid pixels: binary ECE
  (bins of ``σ(loc)``, mean probability vs. building frequency) and Brier, NLL. Plots
  ``reliability_<dmg|loc>_<split>.png`` (before / after + confidence histogram).
* ``calibration.json``: temperatures, fit sample sizes, metrics per split and head.

Exit codes: 0 OK, 2 environment, 3 data, 4 license, 6 checkpoint / fit split, 8 pathological temperature, 1 other.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from dmgcd.errors import CliResult, ConfigMismatchError, QualityGateError, ResumeError, cli_entry
from dmgcd.inference import T_RANGE, RunModel, resolve_device
from dmgcd.io_utils import atomic_write_json
from dmgcd.logging_utils import setup_logging

__all__ = [
    "N_BINS",
    "FORBIDDEN_FIT_SPLITS",
    "Reservoir",
    "fit_temperature",
    "check_temperature",
    "CalibAccumulator",
    "main",
]

log = logging.getLogger(__name__)

N_BINS = 15
FORBIDDEN_FIT_SPLITS = ("ood_test", "ood_ext")
MAX_PIXELS = 2_000_000


class Reservoir:
    """Uniform sample without replacement of at most ``capacity`` rows from a stream (random keys, seed fixed).

    Every incoming row gets a uniform key; the rows with the smallest keys are kept, which is a uniform sample
    of all rows seen so far, independent of the batch order.
    """

    def __init__(self, capacity: int, seed: int, device: torch.device | str = "cpu") -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.keys: Tensor | None = None
        self.x: Tensor | None = None
        self.y: Tensor | None = None
        self.seen = 0

    def add(self, x: Tensor, y: Tensor) -> None:
        """Offer rows ``x`` ``(N, ...)`` float with targets ``y`` ``(N,)``."""
        n = int(x.shape[0])
        if n == 0:
            return
        self.seen += n
        keys = torch.rand(n, generator=self.gen, device=self.device)
        x, y = x.to(self.device), y.to(self.device)
        if self.keys is not None and self.keys.numel() >= self.capacity:
            keep = keys < self.keys.max()
            keys, x, y = keys[keep], x[keep], y[keep]
            if keys.numel() == 0:
                return
        if self.keys is None:
            self.keys, self.x, self.y = keys, x, y
        else:
            assert self.x is not None and self.y is not None
            self.keys = torch.cat([self.keys, keys])
            self.x = torch.cat([self.x, x])
            self.y = torch.cat([self.y, y])
        if self.keys.numel() > self.capacity:
            idx = torch.topk(self.keys, self.capacity, largest=False).indices
            self.keys, self.x, self.y = self.keys[idx], self.x[idx], self.y[idx]  # type: ignore[index]

    def data(self) -> tuple[Tensor, Tensor]:
        """``(x, y)`` of the sample on the CPU.

        Raises:
            ValueError: nothing was added.
        """
        if self.x is None or self.y is None:
            raise ValueError("reservoir is empty")
        return self.x.cpu(), self.y.cpu()


def _nll(logits: Tensor, target: Tensor, t: Tensor, binary: bool) -> Tensor:
    z = logits / t
    if binary:
        return F.binary_cross_entropy_with_logits(z, target.to(z.dtype))
    return F.cross_entropy(z, target)


def fit_temperature(logits: Tensor, target: Tensor, *, binary: bool, max_iter: int = 100) -> float:
    """Temperature ``T`` minimising the NLL of ``logits / T`` (LBFGS on ``log T``, FP32 / FP64 on the CPU).

    Args:
        logits: ``(N, C)`` damage logits or ``(N,)`` localisation logits.
        target: ``(N,)`` class index (``binary=False``) or 0/1 (``binary=True``).
    """
    z = logits.detach().to(torch.float64).cpu().clone()  # clone: tensors from inference_mode cannot enter autograd
    y = target.detach().cpu().clone()
    y = y.to(torch.float64) if binary else y.long()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        opt.zero_grad()
        loss = _nll(z, y, torch.exp(log_t), binary)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


def check_temperature(name: str, value: float) -> float:
    """``value`` if inside :data:`T_RANGE`, else QualityGateError (exit 8)."""
    lo, hi = T_RANGE
    if not (math.isfinite(value) and lo <= value <= hi):
        raise QualityGateError(f"patologiczna kalibracja: {name} = {value} outside [{lo}, {hi}]",
                               context={"name": name, "value": value, "range": [lo, hi]})
    return value


class CalibAccumulator:
    """Streaming ECE / MCE / Brier / NLL of one head.

    ``kind="multiclass"``: ``probs`` ``(N, C)``, ``target`` class index; bins by the top-1 confidence, accuracy =
    top-1 correct. ``kind="binary"``: ``probs`` ``(N,)`` = P(building), ``target`` 0/1; bins by the probability,
    "accuracy" = building frequency in the bin.
    """

    def __init__(self, kind: str, n_bins: int = N_BINS) -> None:
        if kind not in ("multiclass", "binary"):
            raise ValueError(f"kind must be multiclass or binary, got {kind!r}")
        self.kind, self.n_bins = kind, int(n_bins)
        self.count = np.zeros(self.n_bins, dtype=np.float64)
        self.sum_conf = np.zeros(self.n_bins, dtype=np.float64)
        self.sum_acc = np.zeros(self.n_bins, dtype=np.float64)
        self.brier = 0.0
        self.nll = 0.0
        self.n = 0

    def update(self, probs: Tensor, target: Tensor) -> None:
        """Add pixels (FP32 probabilities)."""
        if target.numel() == 0:
            return
        p = probs.float()
        if self.kind == "multiclass":
            conf, pred = p.max(dim=1)
            acc = (pred == target).to(torch.float32)
            onehot = F.one_hot(target.long(), p.shape[1]).to(torch.float32)
            self.brier += float(((p - onehot) ** 2).sum(dim=1).sum())
            self.nll += float(-torch.log(p.gather(1, target.long().view(-1, 1)).clamp_min(1e-12)).sum())
        else:
            conf = p
            acc = target.to(torch.float32)
            self.brier += float(((p - acc) ** 2).sum())
            self.nll += float(-(acc * torch.log(p.clamp_min(1e-12)) + (1 - acc) * torch.log((1 - p).clamp_min(1e-12))).sum())
        b = torch.clamp((conf * self.n_bins).long(), 0, self.n_bins - 1)
        self.count += torch.bincount(b, minlength=self.n_bins).double().cpu().numpy()
        self.sum_conf += torch.bincount(b, weights=conf.double(), minlength=self.n_bins).cpu().numpy()
        self.sum_acc += torch.bincount(b, weights=acc.double(), minlength=self.n_bins).cpu().numpy()
        self.n += int(target.numel())

    def result(self) -> dict[str, Any]:
        """``{ECE, MCE, Brier, NLL, n, bins: {count, conf, acc}}`` (NaN without pixels)."""
        if self.n == 0:
            return {"ECE": math.nan, "MCE": math.nan, "Brier": math.nan, "NLL": math.nan, "n": 0,
                    "bins": {"count": self.count.tolist(), "conf": [math.nan] * self.n_bins, "acc": [math.nan] * self.n_bins}}
        ok = self.count > 0
        conf = np.where(ok, self.sum_conf / np.maximum(self.count, 1), np.nan)
        acc = np.where(ok, self.sum_acc / np.maximum(self.count, 1), np.nan)
        gap = np.abs(acc - conf)
        ece = float(np.nansum(self.count * np.nan_to_num(gap)) / self.n)
        mce = float(np.nanmax(gap)) if ok.any() else math.nan
        return {"ECE": ece, "MCE": mce, "Brier": self.brier / self.n, "NLL": self.nll / self.n, "n": self.n,
                "bins": {"count": self.count.tolist(), "conf": conf.tolist(), "acc": acc.tolist()}}


def _pixels(rm: RunModel, raw: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Damage logits / class (GT building pixels) and loc logit / target (valid pixels), FP32 on the device."""
    b = rm.to_unit(raw)
    pre_n, post_n = rm.normalize(b["pre"], b["post"])
    loc, dmg = rm.logits(pre_n, post_n)
    gt = b["mask"]
    valid = gt != 255
    bld = valid & (gt >= 1) & (gt <= 3)
    dmg_px = dmg.permute(0, 2, 3, 1)[bld]
    return dmg_px, gt[bld] - 1, loc[valid], (gt[valid] >= 1).long(), bld, valid


def _plot(head: str, split: str, before: dict[str, Any], after: dict[str, Any], t: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_bins = len(before["bins"]["count"])
    centers = (np.arange(n_bins) + 0.5) / n_bins
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="ideal")
    for res, lab, mk in ((before, f"before (ECE {before['ECE']:.3f})", "o-"), (after, f"after T={t:.2f} (ECE {after['ECE']:.3f})", "s-")):
        ax.plot(res["bins"]["conf"], res["bins"]["acc"], mk, ms=4, label=lab)
    ax.set_ylabel("accuracy" if head == "dmg" else "building frequency")
    ax.set_title(f"reliability {head} — {split}", fontsize=9)
    ax.legend(fontsize=7)
    w = 1.0 / n_bins
    axh.bar(centers - w / 4, before["bins"]["count"], width=w / 2, label="before")
    axh.bar(centers + w / 4, after["bins"]["count"], width=w / 2, label="after")
    axh.set_yscale("log")
    axh.set_xlabel("top-1 confidence" if head == "dmg" else "P(building)")
    axh.set_ylabel("pixels")
    fig.tight_layout()
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)


def fit_split_temperatures(rm: RunModel, split: str, max_pixels: int, seed: int = 0) -> dict[str, Any]:
    """Reservoir sample of ``split`` and the two fitted temperatures (range-checked)."""
    res_dmg = Reservoir(max_pixels, seed, rm.device)
    res_loc = Reservoir(max_pixels, seed + 1, rm.device)
    with torch.inference_mode():
        for raw in rm.loader(split):
            dmg_px, dmg_y, loc_px, loc_y, _, _ = _pixels(rm, raw)
            res_dmg.add(dmg_px, dmg_y)
            res_loc.add(loc_px, loc_y)
    xd, yd = res_dmg.data()
    xl, yl = res_loc.data()
    t_dmg = check_temperature("T_dmg", fit_temperature(xd, yd, binary=False))
    t_loc = check_temperature("T_loc", fit_temperature(xl, yl, binary=True))
    return {"T_dmg": t_dmg, "T_loc": t_loc, "n_dmg": int(xd.shape[0]), "n_loc": int(xl.shape[0]),
            "seen_dmg": res_dmg.seen, "seen_loc": res_loc.seen}


def evaluate_split(rm: RunModel, split: str, t_dmg: float, t_loc: float) -> dict[str, dict[str, Any]]:
    """Before / after metrics of both heads on one split (one forward pass per batch)."""
    acc = {(h, w): CalibAccumulator("multiclass" if h == "dmg" else "binary") for h in ("dmg", "loc") for w in ("before", "after")}
    with torch.inference_mode():
        for raw in rm.loader(split):
            dmg_px, dmg_y, loc_px, loc_y, _, _ = _pixels(rm, raw)
            for when, td, tl in (("before", 1.0, 1.0), ("after", t_dmg, t_loc)):
                acc[("dmg", when)].update(torch.softmax(dmg_px / td, dim=1), dmg_y)
                acc[("loc", when)].update(torch.sigmoid(loc_px / tl), loc_y)
    return {h: {w: acc[(h, w)].result() for w in ("before", "after")} for h in ("dmg", "loc")}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m dmgcd.calibration", description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--fit-split", default="val_iid")
    p.add_argument("--eval-splits", default="test_iid,ood_test")
    p.add_argument("--checkpoint", choices=("best", "last"), default="best")
    p.add_argument("--max-pixels", type=int, default=MAX_PIXELS, help="reservoir size per head")
    p.add_argument("--tiles-root", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--procs-per-node", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("calibration"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


@cli_entry("out", command="calibration")
def main(argv: list[str]) -> CliResult:
    """CLI entry point; see the module docstring."""
    args = _parse_args(argv)
    out = Path(args.out)
    setup_logging(out, args.log_level)
    if args.fit_split in FORBIDDEN_FIT_SPLITS:
        raise ConfigMismatchError(f"--fit-split {args.fit_split}: calibration on OOD data would bias the OOD result; use val_iid",
                                  context={"fit_split": args.fit_split})
    eval_splits = [s.strip() for s in str(args.eval_splits).split(",") if s.strip()]
    if not Path(args.run_dir).is_dir():
        raise ResumeError(f"run dir not found: {args.run_dir}", context={"run_dir": str(args.run_dir)})
    device = resolve_device(str(args.device))
    rm = RunModel(Path(args.run_dir), args.checkpoint, device, tiles_root=args.tiles_root, num_workers=args.num_workers,
                  batch_size=args.batch_size, procs_per_node=args.procs_per_node)
    label = rm.name if args.checkpoint == "best" else f"{rm.name}_last"
    run_out = out / label
    run_out.mkdir(parents=True, exist_ok=True)
    fit = fit_split_temperatures(rm, args.fit_split, int(args.max_pixels))
    temp = {"T_dmg": fit["T_dmg"], "T_loc": fit["T_loc"], "run": rm.name, "checkpoint": args.checkpoint, "step": rm.step,
            "checkpoint_sha256": rm.checkpoint_sha256(), "fit_split": args.fit_split, "n_fit_dmg": fit["n_dmg"], "n_fit_loc": fit["n_loc"]}
    atomic_write_json(run_out / "temperature.json", temp)
    metrics: dict[str, Any] = {}
    summary = [f"calibration {label}: T_dmg {fit['T_dmg']:.4f}, T_loc {fit['T_loc']:.4f} (fit {args.fit_split}: "
               f"{fit['n_dmg']:,} building / {fit['n_loc']:,} valid px of {fit['seen_dmg']:,} / {fit['seen_loc']:,})"]
    for split in [args.fit_split, *[s for s in eval_splits if s != args.fit_split]]:
        m = evaluate_split(rm, split, fit["T_dmg"], fit["T_loc"])
        metrics[split] = m
        for head in ("dmg", "loc"):
            _plot(head, split, m[head]["before"], m[head]["after"], fit[f"T_{head}"], run_out / f"reliability_{head}_{split}.png")
            b, a = m[head]["before"], m[head]["after"]
            summary.append(f"  {split:<9} {head}: ECE {b['ECE']:.4f} -> {a['ECE']:.4f}, Brier {b['Brier']:.4f} -> {a['Brier']:.4f}, "
                           f"NLL {b['NLL']:.4f} -> {a['NLL']:.4f} ({b['n']:,} px)")
    atomic_write_json(run_out / "calibration.json", {"temperature": temp, "fit": fit, "metrics": metrics, "n_bins": N_BINS})
    return CliResult(status="OK", details={"temperature": temp, "ece": {s: {h: {w: metrics[s][h][w]["ECE"] for w in ("before", "after")}
                                                                          for h in ("dmg", "loc")} for s in metrics}}, summary=summary)


if __name__ == "__main__":
    raise SystemExit(main())
