"""Lovasz-softmax loss (Berman, Rannen Triki, Blaschko, CVPR 2018) for the reduced official-BRIGHT baseline.

Port of ``lovasz_softmax`` / ``lovasz_grad`` from ``bda_benchmark/util_func/lovasz_loss.py`` of
github.com/ChenHongruixuan/BRIGHT @59269142 (file header: "Maxim Berman 2018 ESAT-PSI KU Leuven (MIT License)";
repository Apache-2.0), restricted to the code path the official recipe uses: ``per_image=False``,
``classes="present"``, ``ignore=255``. Computed in FP32 regardless of autocast.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["lovasz_grad", "lovasz_softmax"]


def lovasz_grad(gt_sorted: Tensor) -> Tensor:
    """Gradient of the Lovasz extension w.r.t. sorted errors (``gt_sorted``: float 0/1 vector sorted by error)."""
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax(probas: Tensor, labels: Tensor, ignore: int = 255) -> Tensor:
    """Multi-class Lovasz-softmax over all valid pixels of the batch, averaged over classes present in ``labels``.

    Args:
        probas: ``(B, C, H, W)`` class probabilities (softmax output); cast to float32.
        labels: ``(B, H, W)`` integer labels in ``[0, C)`` or ``ignore``.
        ignore: label value excluded from the loss.

    Returns:
        Scalar float32 loss; ``0 * probas.sum()`` (keeps the graph) when no pixel is valid.
    """
    probas = probas.float()
    c = probas.shape[1]
    flat_p = probas.permute(0, 2, 3, 1).reshape(-1, c)
    flat_l = labels.reshape(-1)
    valid = flat_l != ignore
    if not bool(valid.any()):
        return probas.sum() * 0.0
    vp, vl = flat_p[valid], flat_l[valid]
    losses = []
    for k in range(c):
        fg = (vl == k).float()
        if fg.sum() == 0:
            continue
        errors = (fg - vp[:, k]).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg[perm])))
    if not losses:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()
