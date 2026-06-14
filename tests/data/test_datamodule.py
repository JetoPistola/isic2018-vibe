import numpy as np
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
    train_steps = [type(t).__name__ for t in dm.train_transform._compose.transforms]  # type: ignore[attr-defined]
    eval_steps = [type(t).__name__ for t in dm.eval_transform._compose.transforms]  # type: ignore[attr-defined]
    assert "D4" in train_steps
    assert "Affine" in train_steps
    assert "D4" not in eval_steps
    assert "Affine" not in eval_steps


def test_resize_keeps_mask_binary() -> None:
    transform = SegmentationTransform(image_size=16)
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:25, 5:25] = 1
    out = transform(image, mask)
    assert out["mask"].shape == (1, 16, 16)
    assert torch.all((out["mask"] == 0) | (out["mask"] == 1))
