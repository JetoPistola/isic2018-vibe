"""Lightning callbacks for the training pipeline."""

from __future__ import annotations

from lightning.pytorch import Callback, LightningModule, Trainer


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
