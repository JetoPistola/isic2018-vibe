import numpy as np
import torch

from isic2018.data.fake_dataset import FakeISICDataset


def test_default_item_contract() -> None:
    dataset = FakeISICDataset(length=4, image_size=32)
    item = dataset[0]
    assert set(item) == {"image", "mask"}
    image, mask = item["image"], item["mask"]
    assert image.shape == (3, 32, 32)
    assert mask.shape == (1, 32, 32)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.float32
    assert torch.all((mask == 0) | (mask == 1))


def test_length() -> None:
    assert len(FakeISICDataset(length=7, image_size=16)) == 7


def test_deterministic_for_fixed_seed() -> None:
    a = FakeISICDataset(length=2, image_size=24, seed=123)[1]
    b = FakeISICDataset(length=2, image_size=24, seed=123)[1]
    assert torch.equal(a["image"], b["image"])
    assert torch.equal(a["mask"], b["mask"])


def test_items_vary_across_indices() -> None:
    dataset = FakeISICDataset(length=4, image_size=24, seed=0)
    assert not torch.equal(dataset[0]["image"], dataset[1]["image"])


def test_mask_has_foreground() -> None:
    dataset = FakeISICDataset(length=4, image_size=48, seed=5)
    assert dataset[0]["mask"].sum() > 0


def test_rejects_multiclass() -> None:
    try:
        FakeISICDataset(length=1, image_size=8, num_classes=2)
    except ValueError:
        return
    raise AssertionError("expected ValueError for num_classes != 1")


def test_transform_is_applied() -> None:
    def transform(image: np.ndarray, mask: np.ndarray) -> dict[str, torch.Tensor]:
        return {"image": torch.zeros(3, 4, 4), "mask": torch.ones(1, 4, 4)}

    item = FakeISICDataset(length=1, image_size=8, transform=transform)[0]
    assert item["image"].shape == (3, 4, 4)
    assert torch.all(item["mask"] == 1)
