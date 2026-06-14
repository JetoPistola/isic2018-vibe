"""Per-image segmentation metrics built on ``torchmetrics``.

All three metrics operate on raw logits and binary targets. Predictions are binarized as
``sigmoid(logits) >= threshold`` — the threshold lives in *probability* space and is never
compared against raw logits. Scores are computed **per image** and averaged over all images
accumulated across batches (not globally pixel-pooled), which keeps the three metrics
consistent with each other and with the official ISIC scoring.

Empty-vs-empty convention: when both the prediction and the target are entirely empty, the
image is treated as a perfect match (IoU = Dice = 1.0).
"""

from __future__ import annotations

import torch
from torchmetrics import Metric

_EPS = 1e-7


def _cardinalities(
    logits: torch.Tensor, target: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-image (intersection, pred_sum, target_sum, union).

    ``logits`` and ``target`` are broadcastable to ``[N, ...]``; everything after the batch
    dimension is flattened and reduced per image.
    """
    preds = (torch.sigmoid(logits) >= threshold).float()
    target = (target > 0.5).float()
    batch = preds.shape[0]
    preds_flat = preds.reshape(batch, -1)
    target_flat = target.reshape(batch, -1)

    intersection = (preds_flat * target_flat).sum(dim=1)
    pred_sum = preds_flat.sum(dim=1)
    target_sum = target_flat.sum(dim=1)
    union = pred_sum + target_sum - intersection
    return intersection, pred_sum, target_sum, union


def _per_image_iou(intersection: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    """Per-image IoU with the empty-vs-empty convention (IoU = 1.0)."""
    iou = intersection / (union + _EPS)
    return torch.where(union > 0, iou, torch.ones_like(iou))


class _PerImageMetric(Metric):
    """Base class accumulating a per-image score sum and image count."""

    higher_is_better = True
    full_state_update = False

    score_sum: torch.Tensor
    total: torch.Tensor

    def __init__(self, threshold: float = 0.5) -> None:
        super().__init__()
        self.threshold = threshold
        # torchmetrics' add_state is typed with an unknown default; suppress the
        # third-party-driven unknown-type warnings at these two call sites only.
        self.add_state("score_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")  # pyright: ignore[reportUnknownMemberType]
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")  # pyright: ignore[reportUnknownMemberType]

    def _image_scores(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        scores = self._image_scores(logits, target)
        self.score_sum = self.score_sum + scores.sum()
        self.total = self.total + scores.numel()

    def compute(self) -> torch.Tensor:
        if int(self.total) == 0:
            return torch.tensor(0.0, device=self.score_sum.device)
        return self.score_sum / self.total


class DiceMetric(_PerImageMetric):
    """Mean per-image Dice coefficient."""

    def _image_scores(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        intersection, pred_sum, target_sum, _union = _cardinalities(logits, target, self.threshold)
        denom = pred_sum + target_sum
        dice = (2.0 * intersection) / (denom + _EPS)
        return torch.where(denom > 0, dice, torch.ones_like(dice))


class IoUMetric(_PerImageMetric):
    """Mean per-image IoU (Jaccard index)."""

    def _image_scores(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        intersection, _pred_sum, _target_sum, union = _cardinalities(logits, target, self.threshold)
        return _per_image_iou(intersection, union)


class ISICScore(_PerImageMetric):
    """ISIC 2018 Task 1 score: ``mean(iou if iou >= iou_threshold else 0.0)``.

    Args:
        threshold: Probability threshold to binarize predictions.
        iou_threshold: Per-image IoU below which the image scores ``0.0`` (default 0.65).
    """

    def __init__(self, threshold: float = 0.5, iou_threshold: float = 0.65) -> None:
        super().__init__(threshold=threshold)
        self.iou_threshold = iou_threshold

    def _image_scores(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        intersection, _pred_sum, _target_sum, union = _cardinalities(logits, target, self.threshold)
        iou = _per_image_iou(intersection, union)
        return torch.where(iou >= self.iou_threshold, iou, torch.zeros_like(iou))
