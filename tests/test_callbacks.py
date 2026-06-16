from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from isic2018.callbacks import BestMetricsTracker

# val/isic_score per epoch: the best (0.5) is at epoch 1, not the last epoch.
_EPOCH_SCORES = [0.1, 0.5, 0.3]
# A deliberately high score logged only during the sanity-validation pass; a correct
# tracker must ignore it (ModelCheckpoint never selects a sanity-pass checkpoint).
_SANITY_SCORE = 99.0


class _ToyModule(LightningModule):
    """Logs a scripted per-epoch ``val/isic_score`` so best-epoch selection is deterministic."""

    def __init__(self, scores: Sequence[float]) -> None:
        super().__init__()
        self.scores = list(scores)
        self.param = nn.Parameter(torch.zeros(1))

    def training_step(self, batch: object, batch_idx: int) -> torch.Tensor:
        return (self.param**2).sum()

    def validation_step(self, batch: object, batch_idx: int) -> None:
        return None

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            self.log("val/isic_score", _SANITY_SCORE)
            self.log("val/dice", _SANITY_SCORE)
            return
        score = self.scores[self.current_epoch]
        self.log("val/isic_score", score)
        self.log("val/dice", score)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


def _loader() -> DataLoader[tuple[torch.Tensor, ...]]:
    return DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=2)


def test_tracker_captures_best_epoch_and_agrees_with_checkpoint(tmp_path: Path) -> None:
    tracker = BestMetricsTracker(monitor="val/isic_score", mode="max")
    checkpoint = ModelCheckpoint(dirpath=str(tmp_path), monitor="val/isic_score", mode="max", save_top_k=1)
    trainer = Trainer(
        max_epochs=len(_EPOCH_SCORES),
        callbacks=[checkpoint, tracker],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
        num_sanity_val_steps=2,
    )
    trainer.fit(_ToyModule(_EPOCH_SCORES), _loader(), _loader())

    # Best is the middle epoch, not the last, and the sanity score is ignored.
    assert tracker.best_epoch == 1
    assert tracker.best_metrics is not None
    assert tracker.best_metrics["val/isic_score"] == pytest.approx(0.5)
    assert tracker.best_metrics["val/dice"] == pytest.approx(0.5)

    # The captured best agrees with the checkpoint Lightning actually selected.
    assert checkpoint.best_model_score is not None
    assert float(checkpoint.best_model_score) == pytest.approx(tracker.best_metrics["val/isic_score"])
