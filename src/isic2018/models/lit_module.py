"""LightningModule wrapping a segmentation model, loss, metrics, and optimization."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import MetricCollection

from isic2018.metrics.segmentation import DiceMetric, IoUMetric, ISICScore

OptimizerFactory = Callable[..., Optimizer]
SchedulerFactory = Callable[..., LRScheduler]
Batch = Mapping[str, torch.Tensor]


class LitSegmentation(LightningModule):
    """Binary segmentation training module.

    Receives an already-instantiated ``model`` and ``loss`` plus optimizer/scheduler
    *factories* (Hydra ``_partial_: true``). ``configure_optimizers`` calls
    ``optimizer(self.parameters())`` and, if provided, ``scheduler(optimizer)``.

    Metrics are kept in separate train/val/test collections to avoid state leakage.
    """

    def __init__(
        self,
        model: nn.Module,
        loss: nn.Module,
        optimizer: OptimizerFactory,
        scheduler: SchedulerFactory | None = None,
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.model = model
        self.loss = loss
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.threshold = threshold
        # Only lightweight scalar hparams are saved; the instantiated model/loss and the
        # optimizer/scheduler partials do not serialize cleanly and would bloat checkpoints.
        self.save_hyperparameters(ignore=["model", "loss", "optimizer", "scheduler"])

        metrics = MetricCollection(
            {
                "dice": DiceMetric(threshold=threshold),
                "iou": IoUMetric(threshold=threshold),
                "isic_score": ISICScore(threshold=threshold),
            }
        )
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)

    def _step(self, batch: Batch, metrics: MetricCollection, stage: str) -> torch.Tensor:
        image = batch["image"]
        target = batch["mask"]
        logits = self.model(image)
        loss = self.loss(logits, target)
        metrics.update(logits, target)
        self.log(f"{stage}/loss", loss, prog_bar=(stage != "train"), on_step=(stage == "train"), on_epoch=True)
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=(stage == "val"))
        return loss

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, self.train_metrics, "train")

    def validation_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, self.val_metrics, "val")

    def test_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, self.test_metrics, "test")

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        scheduler = self.scheduler_factory(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
