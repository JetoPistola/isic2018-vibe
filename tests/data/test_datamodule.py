import torch

from isic2018.data.datamodule import ISICDataModule
from isic2018.data.fake_dataset import FakeISICDataset
from isic2018.data.transforms import SegmentationTransform


def _make_datamodule(**kwargs: object) -> ISICDataModule:
    def factory(**factory_kwargs: object) -> FakeISICDataset:
        return FakeISICDataset(image_size=32, **factory_kwargs)  # type: ignore[arg-type]

    defaults: dict[str, object] = dict(
        dataset=factory,
        train_transform=SegmentationTransform(image_size=32, enable_d4=True, rotate_limit=15.0),
        eval_transform=SegmentationTransform(image_size=32),
        train_length=6,
        val_length=4,
        test_length=4,
        batch_size=2,
        num_workers=0,
    )
    defaults.update(kwargs)
    return ISICDataModule(**defaults)  # type: ignore[arg-type]


def test_batches_have_expected_shapes() -> None:
    dm = _make_datamodule()
    dm.setup("fit")
    dm.setup("test")
    for loader in (dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()):
        batch = next(iter(loader))
        assert batch["image"].shape == (2, 3, 32, 32)
        assert batch["mask"].shape == (2, 1, 32, 32)
        assert torch.all((batch["mask"] == 0) | (batch["mask"] == 1))


def test_setup_injects_transforms_at_construction() -> None:
    dm = _make_datamodule()
    dm.setup("fit")
    dm.setup("test")
    # The factory is called per split with the split-appropriate transform.
    assert dm.train_dataset is not None and dm.train_dataset.transform is dm.train_transform  # type: ignore[attr-defined]
    assert dm.val_dataset is not None and dm.val_dataset.transform is dm.eval_transform  # type: ignore[attr-defined]
    assert dm.test_dataset is not None and dm.test_dataset.transform is dm.eval_transform  # type: ignore[attr-defined]


def test_persistent_workers_disabled_without_workers() -> None:
    dm = _make_datamodule(num_workers=0, persistent_workers=True)
    assert dm.persistent_workers is False


def test_train_transform_is_augmented_eval_is_not() -> None:
    dm = _make_datamodule()
    # Augmentation is configured via public attributes (no library internals).
    train_transform: SegmentationTransform = dm.train_transform  # type: ignore[assignment]
    eval_transform: SegmentationTransform = dm.eval_transform  # type: ignore[assignment]
    assert train_transform.enable_d4 is True
    assert train_transform.rotate_limit > 0.0
    assert eval_transform.enable_d4 is False
    assert eval_transform.rotate_limit == 0.0
