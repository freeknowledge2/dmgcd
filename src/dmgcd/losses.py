"""``DamageLoss`` (always FP32) and class weights derived from the train manifest.

Mask: 0 background, 1 intact, 2 damaged, 3 destroyed, 255 ignore.
- L_loc = BCEWithLogits on valid pixels + soft Dice (sigmoid, valid, smooth=1);
- L_dmg on building & valid pixels = CE(weight=w, target=mask-1) + multi-class soft Dice (softmax, mean over
  classes present in the batch); without building pixels ``0.0 * out["dmg"].sum()`` (keeps the graph);
- total = w_loc * L_loc + w_dmg * L_dmg.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dmgcd.data.tables import read_parquet
from dmgcd.errors import DataIntegrityError
from dmgcd.io_utils import atomic_write_json

__all__ = ["IGNORE_INDEX", "DamageLoss", "compute_class_weights", "soft_dice_binary", "soft_dice_multiclass"]

IGNORE_INDEX = 255
_SMOOTH = 1.0


def soft_dice_binary(prob: Tensor, target: Tensor, smooth: float = _SMOOTH) -> Tensor:
    """``1 - (2*sum(p*t) + s) / (sum(p) + sum(t) + s)`` over the given (already masked) pixels."""
    inter = (prob * target).sum()
    return 1.0 - (2.0 * inter + smooth) / (prob.sum() + target.sum() + smooth)


def soft_dice_multiclass(prob: Tensor, target: Tensor, num_classes: int, smooth: float = _SMOOTH) -> Tensor:
    """Mean soft Dice loss over classes present in ``target``.

    Args:
        prob: ``(N, C)`` probabilities of the selected pixels.
        target: ``(N,)`` class indices in ``[0, C)``.
    """
    onehot = F.one_hot(target, num_classes).to(prob.dtype)
    inter = (prob * onehot).sum(0)
    denom = prob.sum(0) + onehot.sum(0)
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    present = onehot.sum(0) > 0
    return dice[present].mean()


class DamageLoss(nn.Module):
    """Localisation + damage loss computed in FP32.

    Args:
        dmg_class_weights: 3 CE weights for classes 1..3 (``derived.json`` -> ``class_weights``).
        w_loc, w_dmg: weights of the two terms.
    """

    def __init__(self, dmg_class_weights: Tensor | Sequence[float], w_loc: float = 1.0, w_dmg: float = 1.0) -> None:
        super().__init__()
        w = torch.as_tensor(dmg_class_weights, dtype=torch.float32).flatten()
        if w.numel() != 3 or not bool(torch.isfinite(w).all()) or bool((w <= 0).any()):
            raise ValueError(f"dmg_class_weights must be 3 finite positive values, got {w.tolist()}")
        self.register_buffer("class_weights", w)
        self.w_loc = float(w_loc)
        self.w_dmg = float(w_dmg)

    def forward(self, out: dict[str, Tensor], mask: Tensor) -> tuple[Tensor, dict[str, float]]:
        """Return ``(total, parts)``; ``parts`` = {loss, loc_bce, loc_dice, dmg_ce, dmg_dice} as floats.

        Raises:
            TypeError: ``out["loc"]`` or ``out["dmg"]`` is not float32.
        """
        loc, dmg = out["loc"], out["dmg"]
        if loc.dtype != torch.float32 or dmg.dtype != torch.float32:
            raise TypeError(f"strata musi być w FP32 (loss must be computed in FP32), got loc {loc.dtype}, dmg {dmg.dtype}")
        loc = loc[:, 0]
        valid = mask != IGNORE_INDEX
        building = (mask >= 1) & (mask <= 3)
        if bool(valid.any()):
            lv = loc[valid]
            tv = building[valid].float()
            loc_bce = F.binary_cross_entropy_with_logits(lv, tv)
            loc_dice = soft_dice_binary(torch.sigmoid(lv), tv)
        else:
            loc_bce = 0.0 * loc.sum()
            loc_dice = 0.0 * loc.sum()
        sel = building & valid
        if bool(sel.any()):
            logits = dmg.permute(0, 2, 3, 1)[sel]  # (N, 3)
            target = (mask[sel] - 1).long()
            dmg_ce = F.cross_entropy(logits, target, weight=self.class_weights.to(logits.device))
            dmg_dice = soft_dice_multiclass(torch.softmax(logits, dim=1), target, 3)
        else:
            dmg_ce = 0.0 * dmg.sum()
            dmg_dice = 0.0 * dmg.sum()
        l_loc = loc_bce + loc_dice
        l_dmg = dmg_ce + dmg_dice
        total = self.w_loc * l_loc + self.w_dmg * l_dmg
        parts = {
            "loss": float(total.detach()),
            "loc_bce": float(loc_bce.detach()),
            "loc_dice": float(loc_dice.detach()),
            "dmg_ce": float(dmg_ce.detach()),
            "dmg_dice": float(dmg_dice.detach()),
        }
        return total, parts


def compute_class_weights(manifest: Path, split: str = "train", out_path: Path | None = None) -> list[float]:
    """Inverse-sqrt-frequency weights of damage classes 1..3 from the manifest pixel counts.

    ``f_c = px_c / sum(px_1..3)``; ``w = f^-0.5``; normalised to mean 1; clamped to [0.5, 10].
    A class with zero pixels gets the upper clamp. Written to ``out_path`` (``run_dir/class_weights.json``)
    when given.

    Raises:
        DataIntegrityError: missing columns, unknown split or no building pixels at all.
    """
    df = read_parquet(Path(manifest))
    cols = ["px_1", "px_2", "px_3"]
    missing = [c for c in [*cols, "split"] if c not in df.columns]
    if missing:
        raise DataIntegrityError(f"{manifest}: missing columns {missing}", context={"manifest": str(manifest)})
    sub = df[df["split"] == split]
    if sub.empty:
        raise DataIntegrityError(f"{manifest}: no tiles in split {split!r}", context={"manifest": str(manifest), "split": split})
    px = sub[cols].to_numpy(dtype=np.float64).sum(axis=0)
    total = float(px.sum())
    if total <= 0:
        raise DataIntegrityError(f"{manifest}: split {split!r} has no building pixels", context={"manifest": str(manifest)})
    f = px / total
    with np.errstate(divide="ignore"):
        w = np.where(f > 0, f ** -0.5, np.inf)
    finite = np.isfinite(w)
    w = np.where(finite, w / w[finite].mean(), 10.0)
    w = np.clip(w, 0.5, 10.0)
    weights = [float(v) for v in w]
    if out_path is not None:
        atomic_write_json(
            Path(out_path),
            {"split": split, "class_pixels": {c: float(v) for c, v in zip(cols, px)}, "frequency": f.tolist(), "weights": weights,
             "computed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
        )
    return weights
