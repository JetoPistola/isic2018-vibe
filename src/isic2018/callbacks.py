"""Lightning callbacks for the training pipeline."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import WandbLogger

from isic2018.data.transforms import IMAGENET_MEAN, IMAGENET_STD

log = logging.getLogger(__name__)


class BestMetricsTracker(Callback):
    """Snapshots the validation metrics of the best-monitored epoch.

    Reads ``trainer.callback_metrics`` in :meth:`on_validation_end` — the same hook
    ``ModelCheckpoint`` uses to read its monitor, and the point at which epoch-reduced
    (``on_epoch=True``) values are finalized — so the captured metrics correspond to the
    checkpoint ``ModelCheckpoint`` actually selects (given the same monitor/mode), without
    reloading the checkpoint file. Lightning's pre-training sanity-validation pass is
    skipped, since no checkpoint is selected from it.

    Captured values are converted to plain Python floats so they serialize cleanly to YAML
    and to W&B run summaries.

    The best-so-far state is checkpointable via :meth:`state_dict`/:meth:`load_state_dict`, so
    Lightning persists it inside the training checkpoint and restores it when a fold is resumed
    with ``ckpt_path``. For the persisted snapshot to include the current epoch, this callback
    must run *before* ``ModelCheckpoint`` writes the checkpoint in ``on_validation_end`` — the
    cross-validation runner orders it first in the callbacks list for exactly this reason.

    Args:
        monitor: Metric key to track (e.g. ``"val/isic_score"``).
        mode: ``"max"`` or ``"min"`` — the direction in which the monitor improves.
    """

    def __init__(self, monitor: str = "val/isic_score", mode: str = "max") -> None:
        super().__init__()
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        self.monitor = monitor
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.best_metrics: dict[str, float] | None = None

    def _is_improvement(self, current: float) -> bool:
        if self.best_score is None:
            return True
        return current > self.best_score if self.mode == "max" else current < self.best_score

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        current = float(metrics[self.monitor])
        if not self._is_improvement(current):
            return
        self.best_score = current
        self.best_epoch = int(trainer.current_epoch)
        self.best_metrics = {
            key: float(value) for key, value in metrics.items() if key.startswith("val/")
        }

    def state_dict(self) -> dict[str, Any]:
        """Persist the best-so-far state so it survives a checkpointed fold resume."""
        return {
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the best-so-far state captured by :meth:`state_dict`."""
        self.best_score = state_dict.get("best_score")
        self.best_epoch = state_dict.get("best_epoch")
        self.best_metrics = state_dict.get("best_metrics")


# W&B mask-overlay class labels: binary foreground/background segmentation.
_CLASS_LABELS = {0: "background", 1: "lesion"}


def select_log_indices(n: int, num_images: int) -> np.ndarray:
    """Return evenly spaced sample positions across ``range(n)`` for logging.

    Picks ``min(num_images, n)`` positions spread across ``[0, n - 1]`` (deduplicated), so the
    selection is reproducible with no RNG and — for a fixed validation set — identical across
    epochs and reruns. Returns an empty array when ``num_images`` or ``n`` is zero.
    """
    if num_images <= 0 or n <= 0:
        return np.empty(0, dtype=int)
    positions = np.linspace(0, n - 1, num=min(num_images, n)).round().astype(int)
    return np.unique(positions)


def build_overlay_payload(
    images: torch.Tensor,
    gt_masks: torch.Tensor,
    pred_masks: torch.Tensor,
    indices: Sequence[int],
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[list[np.ndarray], list[dict[str, dict[str, Any]]], list[str]]:
    """Build denormalized RGB images, W&B mask overlays, and captions for logging.

    Accepts tensors that may live on a non-CPU device (the forward runs on ``pl_module.device``);
    every tensor is ``detach().cpu()``-ed before any NumPy conversion. ``images`` is a normalized
    ``[N, 3, H, W]`` batch; ``gt_masks``/``pred_masks`` are ``[N, 1, H, W]`` (or ``[N, H, W]``)
    binary masks. Returns lists aligned by sample: ``uint8`` HWC images, ``{"ground_truth",
    "prediction"}`` mask dicts, and index-based captions.
    """
    images_cpu = images.detach().cpu()
    gt_cpu = gt_masks.detach().cpu()
    pred_cpu = pred_masks.detach().cpu()

    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    rgb_images: list[np.ndarray] = []
    masks: list[dict[str, dict[str, Any]]] = []
    captions: list[str] = []
    for i in range(images_cpu.shape[0]):
        denorm = (images_cpu[i] * std_t + mean_t).clamp(0.0, 1.0)
        rgb = (denorm * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()
        rgb_images.append(rgb)

        gt = (gt_cpu[i].squeeze(0) > 0.5).to(torch.uint8).numpy()
        pred = (pred_cpu[i].squeeze(0) > 0.5).to(torch.uint8).numpy()
        masks.append(
            {
                "ground_truth": {"mask_data": gt, "class_labels": _CLASS_LABELS},
                "prediction": {"mask_data": pred, "class_labels": _CLASS_LABELS},
            }
        )
        captions.append(f"val idx {int(indices[i])}")
    return rgb_images, masks, captions


class WandbValImageLogger(Callback):
    """Logs a fixed set of validation prediction overlays to W&B at each epoch's end.

    At the end of every validation epoch, selects a deterministic set of validation samples
    (evenly spaced, cached on first use), runs the model on them, and logs each as the
    denormalized input image with ground-truth and predicted masks overlaid (W&B native mask
    overlays). The same images are shown every epoch and rerun for a given validation set, so
    predictions stay visually comparable over time.

    The callback is self-gating: it is a no-op when logging is disabled (``num_images == 0``),
    during the sanity-validation pass, when the trainer's logger is not a
    :class:`~lightning.pytorch.loggers.WandbLogger`, or when no validation data is available.
    It must never abort an otherwise valid training run because of optional media logging.

    Args:
        num_images: Number of validation images to log per epoch. Must be ``>= 0``; ``0``
            disables logging.
        key: W&B media key under which the overlays are logged.
    """

    def __init__(self, num_images: int = 5, key: str = "val/predictions") -> None:
        super().__init__()
        if num_images < 0:
            raise ValueError(f"num_images must be >= 0, got {num_images}")
        self.num_images = num_images
        self.key = key
        self._indices: np.ndarray | None = None

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.num_images == 0 or trainer.sanity_checking:
            return
        logger = trainer.logger
        if not isinstance(logger, WandbLogger):
            return

        datamodule = cast(Any, trainer).datamodule
        dataset = getattr(datamodule, "val_dataset", None) if datamodule is not None else None
        if dataset is None or len(dataset) == 0:
            log.warning("WandbValImageLogger: no validation dataset available; skipping image logging.")
            return

        if self._indices is None:
            self._indices = select_log_indices(len(dataset), self.num_images)
        indices = [int(i) for i in self._indices]
        if not indices:
            return

        samples = [dataset[i] for i in indices]
        images = torch.stack([sample["image"] for sample in samples]).to(pl_module.device)
        gt_masks = torch.stack([sample["mask"] for sample in samples]).to(pl_module.device)
        threshold = float(getattr(pl_module, "threshold", 0.5))

        with torch.no_grad():
            logits = cast(torch.Tensor, pl_module(images))
            pred_masks = (torch.sigmoid(logits) >= threshold).float()

        mean, std = self._normalization_stats(trainer)
        rgb_images, masks, captions = build_overlay_payload(images, gt_masks, pred_masks, indices, mean, std)
        logger.log_image(
            key=self.key,
            images=rgb_images,
            masks=masks,
            caption=captions,
            step=trainer.global_step,
        )

    @staticmethod
    def _normalization_stats(trainer: Trainer) -> tuple[Sequence[float], Sequence[float]]:
        """Read the eval transform's normalization stats, falling back to ImageNet constants."""
        transform = getattr(cast(Any, trainer).datamodule, "eval_transform", None)
        mean = getattr(transform, "normalize_mean", IMAGENET_MEAN)
        std = getattr(transform, "normalize_std", IMAGENET_STD)
        return mean, std
