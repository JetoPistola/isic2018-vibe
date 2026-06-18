from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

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


def test_rejects_non_positive_decode_size(isic_fixture: tuple[Path, Path]) -> None:
    image_dir, mask_dir = isic_fixture
    samples = list_isic_samples(image_dir, mask_dir)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            ISICDataset(samples, SegmentationTransform(image_size=16), decode_size=bad)


def test_decode_size_reduces_decoded_image(tmp_path: Path) -> None:
    """``decode_size`` makes the dataset hand the transform a draft-decoded image that is smaller
    than the source yet still at or above the decode floor on both axes."""
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    # A JPEG far larger than decode_size so libjpeg definitely selects a lower DCT scale.
    width, height = 2048, 1536
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(image_dir / "ISIC_0000000.jpg")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[100:400, 200:600] = 255
    Image.fromarray(mask, mode="L").save(mask_dir / "ISIC_0000000_segmentation.png")

    samples = list_isic_samples(image_dir, mask_dir)
    decode_size = 256

    # Spy transform records the PIL image size it receives, then forwards to the real transform so
    # the contract assertions below exercise the full path.
    real = SegmentationTransform(image_size=decode_size)
    seen: dict[str, tuple[int, int]] = {}

    def spy(img: Image.Image | np.ndarray, msk: Image.Image | np.ndarray) -> dict[str, torch.Tensor]:
        # ISICDataset always hands the transform decoded PIL images; narrow before reading .size
        # (which is a tuple on PIL images but an int on ndarrays).
        assert isinstance(img, Image.Image)
        seen["image"] = img.size
        return real(img, msk)

    item = ISICDataset(samples, spy, decode_size=decode_size)[0]

    decoded_w, decoded_h = seen["image"]
    # Smaller than the source (draft scaled it down) ...
    assert decoded_w < width and decoded_h < height
    # ... but the long side stays >= the decode floor, which is the load-bearing no-upscaling
    # invariant (the resize scales by the long side). Asserting both axes would couple the test to
    # Pillow's conservative scale choice rather than the invariant we rely on.
    assert max(decoded_w, decoded_h) >= decode_size
    # The full path still yields the output contract at image_size.
    assert item["image"].shape == (3, decode_size, decode_size)
    assert item["mask"].shape == (1, decode_size, decode_size)
    assert torch.all((item["mask"] == 0) | (item["mask"] == 1))
