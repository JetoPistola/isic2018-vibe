from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from isic2018.callbacks import (
    BestMetricsTracker,
    WandbValImageLogger,
    build_overlay_payload,
    select_log_indices,
)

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


def test_tracker_state_dict_round_trip() -> None:
    tracker = BestMetricsTracker(monitor="val/isic_score", mode="max")
    tracker.best_score = 0.7
    tracker.best_epoch = 3
    tracker.best_metrics = {"val/isic_score": 0.7, "val/dice": 0.8}

    restored = BestMetricsTracker(monitor="val/isic_score", mode="max")
    restored.load_state_dict(tracker.state_dict())

    assert restored.best_score == pytest.approx(0.7)
    assert restored.best_epoch == 3
    assert restored.best_metrics == {"val/isic_score": 0.7, "val/dice": 0.8}


def test_tracker_state_is_persisted_in_last_checkpoint(tmp_path: Path) -> None:
    """The tracker's best-so-far is written into ``last.ckpt`` (so a resumed fold restores it).

    The scores increase so the best is the *final* epoch: this fails if ``BestMetricsTracker``
    ever runs after ``ModelCheckpoint`` (the checkpoint would capture stale pre-final-epoch
    state). Uses the production ``_build_fold_callbacks`` to pin that ordering.
    """
    from isic2018.cross_validate import _build_fold_callbacks  # pyright: ignore[reportPrivateUsage]

    increasing_scores = [0.1, 0.3, 0.5]
    tracker = BestMetricsTracker(monitor="val/isic_score", mode="max")
    callbacks = _build_fold_callbacks(tmp_path, tracker, logging_enabled=False, num_val_images=0)
    trainer = Trainer(
        max_epochs=len(increasing_scores),
        callbacks=callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
        num_sanity_val_steps=0,
    )
    trainer.fit(_ToyModule(increasing_scores), _loader(), _loader())

    ckpt = torch.load(tmp_path / "checkpoints" / "last.ckpt", weights_only=False)
    saved_state = ckpt["callbacks"][tracker.state_key]

    restored = BestMetricsTracker(monitor="val/isic_score", mode="max")
    restored.load_state_dict(saved_state)
    assert restored.best_epoch == 2  # the final, best epoch
    assert restored.best_metrics is not None
    assert restored.best_metrics["val/isic_score"] == pytest.approx(0.5)


# --- WandbValImageLogger ------------------------------------------------------------------


class _FakeDataset:
    """Tiny deterministic validation dataset yielding the ``{"image", "mask"}`` contract."""

    def __init__(self, n: int, size: int = 4) -> None:
        self._items = [
            {
                "image": torch.full((3, size, size), float(i)),
                "mask": (torch.arange(size * size).reshape(1, size, size) % 2).float(),
            }
            for i in range(n)
        ]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._items[index]


class _StubModule(nn.Module):
    """Minimal module exposing ``device``/``threshold`` and a deterministic forward."""

    def __init__(self) -> None:
        super().__init__()
        self.threshold = 0.5
        self.conv = nn.Conv2d(3, 1, kernel_size=1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.conv(image)


class _StubDataModule:
    def __init__(self, val_dataset: object, eval_transform: object = None) -> None:
        self.val_dataset = val_dataset
        self.eval_transform = eval_transform


class _StubTrainer:
    def __init__(
        self, logger: object, datamodule: object, *, sanity_checking: bool = False, global_step: int = 42
    ) -> None:
        self.logger = logger
        self.datamodule = datamodule
        self.sanity_checking = sanity_checking
        self.global_step = global_step


class _RecordingWandbLogger(WandbLogger):
    """A real ``WandbLogger`` (so ``isinstance`` passes) with ``log_image`` captured."""

    def __init__(self, save_dir: str) -> None:
        super().__init__(save_dir=save_dir, project="test", offline=True)
        self.calls: list[dict[str, Any]] = []

    def log_image(self, key: str, images: list[Any], step: int | None = None, **kwargs: Any) -> None:
        self.calls.append({"key": key, "images": images, "step": step, **kwargs})


def test_select_log_indices_is_deterministic_and_bounded() -> None:
    # Evenly spaced, stable across calls, and within bounds.
    first = select_log_indices(10, 5)
    second = select_log_indices(10, 5)
    assert np.array_equal(first, second)
    assert first.tolist() == [0, 2, 4, 7, 9]  # np.round is round-half-to-even (4.5 -> 4)
    assert first.min() >= 0 and first.max() < 10

    # Clamp when more images than samples are requested (deduplicated, never exceeds n).
    assert select_log_indices(3, 5).tolist() == [0, 1, 2]
    # Disabled / empty cases.
    assert select_log_indices(10, 0).tolist() == []
    assert select_log_indices(0, 5).tolist() == []


def test_build_payload_denormalizes_and_builds_masks() -> None:
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    # Pixel value 128 normalized with mean/std=0.5 must round-trip back to 128.
    pixel = 128.0 / 255.0
    normalized = (pixel - 0.5) / 0.5
    images = torch.full((2, 3, 4, 4), normalized, requires_grad=True)  # requires_grad => detach() needed
    gt = torch.zeros(2, 1, 4, 4)
    gt[:, :, :2, :] = 1.0
    pred = torch.ones(2, 1, 4, 4)

    rgb_images, masks, captions = build_overlay_payload(images, gt, pred, indices=[3, 7], mean=mean, std=std)

    assert len(rgb_images) == len(masks) == len(captions) == 2
    assert rgb_images[0].shape == (4, 4, 3) and rgb_images[0].dtype == np.uint8
    assert int(rgb_images[0][0, 0, 0]) == 128  # denormalization is correct

    entry = masks[0]
    assert set(entry) == {"ground_truth", "prediction"}
    gt_mask = entry["ground_truth"]["mask_data"]
    assert gt_mask.shape == (4, 4)
    assert entry["ground_truth"]["class_labels"] == {0: "background", 1: "lesion"}
    assert gt_mask[0].tolist() == [1, 1, 1, 1]  # top two rows are foreground
    assert gt_mask[-1].tolist() == [0, 0, 0, 0]  # bottom rows are background
    assert (entry["prediction"]["mask_data"] == 1).all()
    assert captions == ["val idx 3", "val idx 7"]


def test_logger_rejects_negative_num_images() -> None:
    with pytest.raises(ValueError, match="num_images"):
        WandbValImageLogger(num_images=-1)


def test_logger_logs_images_with_aligned_payload(tmp_path: Path) -> None:
    logger = _RecordingWandbLogger(save_dir=str(tmp_path))
    datamodule = _StubDataModule(_FakeDataset(8))
    trainer = _StubTrainer(logger, datamodule, global_step=99)
    callback = WandbValImageLogger(num_images=3, key="val/predictions")

    callback.on_validation_epoch_end(trainer, _StubModule())  # type: ignore[arg-type]

    assert len(logger.calls) == 1
    call = logger.calls[0]
    assert call["key"] == "val/predictions"
    assert call["step"] == 99
    # images, masks, and caption lists are aligned and match the selected count.
    assert len(call["images"]) == 3
    assert len(call["masks"]) == 3
    assert len(call["caption"]) == 3
    assert all(set(m) == {"ground_truth", "prediction"} for m in call["masks"])


@pytest.mark.parametrize(
    ("kwargs", "logger_factory"),
    [
        ({"sanity_checking": True}, True),  # sanity pass: no logging
        ({}, False),  # non-WandbLogger: no logging
    ],
)
def test_logger_is_noop_when_gated(tmp_path: Path, kwargs: dict[str, Any], logger_factory: bool) -> None:
    recorder: list[Any]
    if logger_factory:
        logger: Any = _RecordingWandbLogger(save_dir=str(tmp_path))
        recorder = logger.calls
    else:
        recorder = []

        class _NonWandb:
            def log_image(self, **kwargs: Any) -> None:
                recorder.append(kwargs)

        logger = _NonWandb()

    datamodule = _StubDataModule(_FakeDataset(8))
    trainer = _StubTrainer(logger, datamodule, **kwargs)
    callback = WandbValImageLogger(num_images=3)

    callback.on_validation_epoch_end(trainer, _StubModule())  # type: ignore[arg-type]

    assert recorder == []


def test_logger_noop_on_empty_val_dataset(tmp_path: Path) -> None:
    logger = _RecordingWandbLogger(save_dir=str(tmp_path))
    trainer = _StubTrainer(logger, _StubDataModule(_FakeDataset(0)))
    callback = WandbValImageLogger(num_images=3)

    callback.on_validation_epoch_end(trainer, _StubModule())  # type: ignore[arg-type]

    assert logger.calls == []


def test_build_fold_callbacks_includes_image_logger_with_configured_count(tmp_path: Path) -> None:
    from isic2018.cross_validate import _build_fold_callbacks  # pyright: ignore[reportPrivateUsage]

    tracker = BestMetricsTracker()
    callbacks = _build_fold_callbacks(tmp_path, tracker, logging_enabled=True, num_val_images=3)
    image_loggers = [cb for cb in callbacks if isinstance(cb, WandbValImageLogger)]
    assert len(image_loggers) == 1
    assert image_loggers[0].num_images == 3

    # Disabled logging path adds no image logger.
    no_log = _build_fold_callbacks(tmp_path, tracker, logging_enabled=False, num_val_images=3)
    assert not any(isinstance(cb, WandbValImageLogger) for cb in no_log)
