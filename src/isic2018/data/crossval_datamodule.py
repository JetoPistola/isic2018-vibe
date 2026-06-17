"""K-fold cross-validation data module for the real ISIC 2018 training split.

Unlike :class:`~isic2018.data.datamodule.ISICDataModule` (which builds length/seed-based
synthetic splits), this module partitions the *real* training images into ``num_folds``
folds and exposes the ``fold``-th train/validation split. It deliberately provides only
train and validation dataloaders: the official ISIC validation/test splits are never used,
and "validation" here means the held-out fold of the training data.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from PIL import Image
from torch.utils.data import DataLoader

from isic2018.data.isic_dataset import ISICDataset, list_isic_samples

Transform = Callable[[Image.Image | np.ndarray, Image.Image | np.ndarray], dict[str, torch.Tensor]]


def kfold_indices(n: int, num_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_indices, val_indices)`` for each of ``num_folds`` folds.

    Indices ``range(n)`` are shuffled with a seeded NumPy generator and partitioned into
    ``num_folds`` near-equal validation folds (KFold-with-shuffle semantics). Validation
    folds are disjoint and jointly cover every index; train indices are the complement.

    Raises:
        ValueError: if ``num_folds < 2`` or ``num_folds > n`` (which would yield empty
            validation folds).
    """
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {num_folds}")
    if num_folds > n:
        raise ValueError(f"num_folds ({num_folds}) cannot exceed the number of samples ({n})")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    folds = np.array_split(permutation, num_folds)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(num_folds):
        val_indices = folds[i]
        train_indices = np.concatenate([folds[j] for j in range(num_folds) if j != i])
        splits.append((train_indices, val_indices))
    return splits


class ISICCrossValDataModule(LightningDataModule):
    """Builds train/val dataloaders for one cross-validation fold of the ISIC training split.

    Args:
        image_dir / mask_dir: Directories holding the training images and segmentation masks.
        train_transform: Transform applied to the training fold (augmented).
        eval_transform: Transform applied to the held-out validation fold (no augmentation).
        fold: Zero-based fold index to use (must satisfy ``0 <= fold < num_folds``).
        num_folds: Total number of cross-validation folds.
        split_seed: Seed for the deterministic fold partition (independent of the training seed).
        decode_size: JPEG draft-decode hint forwarded to both datasets (see :class:`ISICDataset`);
            ``None`` decodes at full resolution. It is the decode resolution, not a resize target —
            the transforms own ``image_size``.
        batch_size / num_workers / pin_memory / persistent_workers: Dataloader knobs, matching
            :class:`~isic2018.data.datamodule.ISICDataModule`.
    """

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        train_transform: Transform,
        eval_transform: Transform,
        fold: int = 0,
        num_folds: int = 5,
        split_seed: int = 42,
        decode_size: int | None = None,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = False,
        persistent_workers: bool = True,
    ) -> None:
        super().__init__()
        if not 0 <= fold < num_folds:
            raise ValueError(f"fold must satisfy 0 <= fold < num_folds ({num_folds}), got {fold}")
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.train_transform = train_transform
        self.eval_transform = eval_transform
        self.fold = fold
        self.num_folds = num_folds
        self.split_seed = split_seed
        self.decode_size = decode_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        # persistent_workers requires at least one worker process.
        self.persistent_workers = persistent_workers and num_workers > 0

        # Populated in setup(); kept inspectable so fold disjointness/coverage is testable.
        self.train_indices: np.ndarray | None = None
        self.val_indices: np.ndarray | None = None
        self.train_dataset: ISICDataset | None = None
        self.val_dataset: ISICDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        samples = list_isic_samples(self.image_dir, self.mask_dir)
        train_indices, val_indices = kfold_indices(len(samples), self.num_folds, self.split_seed)[self.fold]
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.train_dataset = ISICDataset(
            [samples[int(i)] for i in train_indices], self.train_transform, decode_size=self.decode_size
        )
        self.val_dataset = ISICDataset(
            [samples[int(i)] for i in val_indices], self.eval_transform, decode_size=self.decode_size
        )

    def _dataloader(self, dataset: ISICDataset, *, shuffle: bool) -> DataLoader[dict[str, torch.Tensor]]:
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
            raise RuntimeError("setup() must be called before train_dataloader()")
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        if self.val_dataset is None:
            raise RuntimeError("setup() must be called before val_dataloader()")
        return self._dataloader(self.val_dataset, shuffle=False)
