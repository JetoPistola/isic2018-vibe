"""Lightning data module for ISIC segmentation.

This is the *real* data module used regardless of the underlying dataset source. Today it
is wired to :class:`~isic2018.data.fake_dataset.FakeISICDataset`, but it is dataset-agnostic:
to train on real ISIC 2018 data, point ``dataset`` at a real ``Dataset`` factory whose items
match the ``{"image": [C, H, W], "mask": [1, H, W]}`` contract (e.g. one that reads image and
ground-truth mask files from disk). The data module owns split-specific transform assignment,
so the same dataset factory is reused for train/val/test with different transforms.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

Transform = Callable[[np.ndarray, np.ndarray], dict[str, torch.Tensor]]
DatasetFactory = Callable[..., Dataset[dict[str, torch.Tensor]]]


class ISICDataModule(LightningDataModule):
    """Builds train/val/test dataloaders from a dataset factory and per-split transforms.

    Args:
        dataset: A partial dataset factory (``_partial_: true`` in Hydra) called with the
            split-appropriate ``transform`` and ``length`` at ``setup`` time. It must accept
            ``transform`` and ``length`` keyword arguments.
        train_transform: Transform applied to the training split (augmented).
        eval_transform: Transform applied to validation and test splits (no augmentation).
        train_length / val_length / test_length: Number of samples per split.
        batch_size: Batch size for all dataloaders.
        num_workers: Worker processes per dataloader.
        pin_memory: Pin host memory (useful on CUDA; left off by default for Mac).
        persistent_workers: Keep workers alive between epochs. Forced ``False`` when
            ``num_workers == 0`` (PyTorch rejects that combination).
    """

    def __init__(
        self,
        dataset: DatasetFactory,
        train_transform: Transform,
        eval_transform: Transform,
        train_length: int = 128,
        val_length: int = 32,
        test_length: int = 32,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = False,
        persistent_workers: bool = True,
    ) -> None:
        super().__init__()
        self.dataset_factory = dataset
        self.train_transform = train_transform
        self.eval_transform = eval_transform
        self.train_length = train_length
        self.val_length = val_length
        self.test_length = test_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        # persistent_workers requires at least one worker process.
        self.persistent_workers = persistent_workers and num_workers > 0

        self.train_dataset: Dataset[dict[str, torch.Tensor]] | None = None
        self.val_dataset: Dataset[dict[str, torch.Tensor]] | None = None
        self.test_dataset: Dataset[dict[str, torch.Tensor]] | None = None

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = self.dataset_factory(length=self.train_length, seed=0, transform=self.train_transform)
            self.val_dataset = self.dataset_factory(length=self.val_length, seed=10_000, transform=self.eval_transform)
        if stage in (None, "validate") and self.val_dataset is None:
            self.val_dataset = self.dataset_factory(length=self.val_length, seed=10_000, transform=self.eval_transform)
        if stage in (None, "test"):
            self.test_dataset = self.dataset_factory(
                length=self.test_length, seed=20_000, transform=self.eval_transform
            )

    def _dataloader(
        self, dataset: Dataset[dict[str, torch.Tensor]], *, shuffle: bool
    ) -> DataLoader[dict[str, torch.Tensor]]:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def train_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        if self.train_dataset is None:
            raise RuntimeError("setup(stage='fit') must be called before train_dataloader()")
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        if self.val_dataset is None:
            raise RuntimeError("setup() must be called before val_dataloader()")
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        if self.test_dataset is None:
            raise RuntimeError("setup(stage='test') must be called before test_dataloader()")
        return self._dataloader(self.test_dataset, shuffle=False)
