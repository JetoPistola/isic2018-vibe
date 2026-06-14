"""Combined BCE + Dice loss for binary segmentation."""

from __future__ import annotations

import segmentation_models_pytorch as smp  # pyright: ignore[reportMissingTypeStubs]  # no stubs / py.typed
import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Weighted sum of ``BCEWithLogitsLoss`` and a binary Dice loss.

    The loss operates on raw logits ``[N, 1, H, W]`` against binary targets of the same
    shape. It is computed as ``bce_weight * bce + dice_weight * dice``.

    Args:
        bce_weight: Weight on the BCE term.
        dice_weight: Weight on the Dice term.
        pos_weight: Optional positive-class weight for BCE. ``BCEWithLogitsLoss`` expects a
            tensor, so a scalar (or ``None``) passed from YAML is converted internally.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        pos_weight_tensor = None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce_loss = self.bce(logits, target)
        dice_loss = self.dice(logits, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
