from pathlib import Path

import pytest
import torch

from isic2018.data.isic_dataset import ISICDataset, list_isic_samples
from isic2018.data.transforms import SegmentationTransform


def test_list_isic_samples_pairs_and_sorts(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    samples = list_isic_samples(image_dir, mask_dir)

    assert len(samples) == 12
    stems = [image.stem for image, _ in samples]
    assert stems == sorted(stems)
    for image, mask in samples:
        assert mask.name == f"{image.stem}_segmentation.png"
        assert mask.is_file()


def test_list_isic_samples_skips_non_images(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    names = [image.name for image, _ in list_isic_samples(image_dir, mask_dir)]
    assert "ATTRIBUTION.txt" not in names


def test_list_isic_samples_missing_mask(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    next(mask_dir.glob("*.png")).unlink()
    with pytest.raises(FileNotFoundError):
        list_isic_samples(image_dir, mask_dir)


def test_list_isic_samples_empty_dir(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        list_isic_samples(image_dir, mask_dir)


def test_dataset_returns_tensor_contract(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    samples = list_isic_samples(image_dir, mask_dir)
    dataset = ISICDataset(samples, SegmentationTransform(image_size=16))

    item = dataset[0]
    assert item["image"].shape == (3, 16, 16)
    assert item["mask"].shape == (1, 16, 16)
    assert item["image"].dtype == torch.float32
    assert torch.all((item["mask"] == 0) | (item["mask"] == 1))
    assert len(dataset) == 12
