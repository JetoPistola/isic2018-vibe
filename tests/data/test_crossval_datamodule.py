from pathlib import Path

import numpy as np
import pytest

from isic2018.data.crossval_datamodule import ISICCrossValDataModule, kfold_indices
from isic2018.data.transforms import SegmentationTransform


def test_kfold_indices_disjoint_and_covers() -> None:
    splits = kfold_indices(20, 5, seed=0)
    assert len(splits) == 5

    all_val = np.concatenate([val for _, val in splits])
    assert sorted(all_val.tolist()) == list(range(20))

    for train, val in splits:
        assert set(train.tolist()).isdisjoint(val.tolist())
        assert sorted(train.tolist() + val.tolist()) == list(range(20))


def test_kfold_indices_deterministic() -> None:
    a = kfold_indices(17, 4, seed=7)
    b = kfold_indices(17, 4, seed=7)
    for (train_a, val_a), (train_b, val_b) in zip(a, b, strict=True):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)


@pytest.mark.parametrize("num_folds", [1, 21])
def test_kfold_indices_rejects_bad_fold_count(num_folds: int) -> None:
    with pytest.raises(ValueError):
        kfold_indices(20, num_folds, seed=0)


def _make_datamodule(image_dir: Path, mask_dir: Path, **kwargs: object) -> ISICCrossValDataModule:
    defaults: dict[str, object] = dict(
        image_dir=image_dir,
        mask_dir=mask_dir,
        train_transform=SegmentationTransform(image_size=16, enable_d4=True, rotate_limit=15.0),
        eval_transform=SegmentationTransform(image_size=16),
        fold=0,
        num_folds=3,
        batch_size=2,
        num_workers=0,
    )
    defaults.update(kwargs)
    return ISICCrossValDataModule(**defaults)  # type: ignore[arg-type]


def test_fold_split_is_disjoint_and_covers(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    dm = _make_datamodule(image_dir, mask_dir, fold=1, num_folds=3)
    dm.setup("fit")

    assert dm.train_indices is not None and dm.val_indices is not None
    train_indices = set(dm.train_indices.tolist())
    val_indices = set(dm.val_indices.tolist())
    assert train_indices.isdisjoint(val_indices)
    assert train_indices | val_indices == set(range(12))


def test_only_train_and_val_dataloaders(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    dm = _make_datamodule(image_dir, mask_dir)
    dm.setup("fit")

    # The official test split is never used: no test_dataloader is defined on the class.
    assert "test_dataloader" not in type(dm).__dict__
    assert "train_dataloader" in type(dm).__dict__
    assert "val_dataloader" in type(dm).__dict__

    train_batch = next(iter(dm.train_dataloader()))
    val_batch = next(iter(dm.val_dataloader()))
    assert train_batch["image"].shape[1:] == (3, 16, 16)
    assert val_batch["mask"].shape[1:] == (1, 16, 16)


def test_rejects_out_of_range_fold(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    with pytest.raises(ValueError):
        _make_datamodule(image_dir, mask_dir, fold=3, num_folds=3)


def test_forwards_decode_size_to_both_datasets(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    dm = _make_datamodule(image_dir, mask_dir, decode_size=128)
    dm.setup("fit")

    assert dm.train_dataset is not None and dm.val_dataset is not None
    assert dm.train_dataset.decode_size == 128
    assert dm.val_dataset.decode_size == 128
