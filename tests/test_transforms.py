import numpy as np
import pytest
import torch

from isic2018.data.transforms import SegmentationTransform


@pytest.mark.parametrize(
    ("height", "width"),
    [
        (40, 100),  # landscape: width is the longer side
        (100, 40),  # portrait: height is the longer side
    ],
)
def test_letterbox_preserves_aspect_ratio_with_centered_padding(height: int, width: int) -> None:
    image_size = 32
    transform = SegmentationTransform(image_size=image_size)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.ones((height, width), dtype=np.uint8)  # fully foreground

    out = transform(image, mask)

    assert out["image"].shape == (3, image_size, image_size)
    assert out["mask"].shape == (1, image_size, image_size)
    assert torch.all((out["mask"] == 0) | (out["mask"] == 1))

    # Expected letterbox geometry from the documented formula.
    scale = image_size / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    pad_left = (image_size - new_width) // 2
    pad_top = (image_size - new_height) // 2

    foreground = out["mask"][0]
    # The content rectangle (all-ones source) is exactly 1; everything outside it is padding (0).
    assert torch.all(foreground[pad_top : pad_top + new_height, pad_left : pad_left + new_width] == 1)
    assert foreground.sum().item() == new_height * new_width

    # Padding is centered along the shorter resized side: leading and trailing all-zero bands
    # are equal, or differ by at most one when the remainder is odd.
    if new_height < image_size:
        trailing = image_size - new_height - pad_top
        assert abs(trailing - pad_top) <= 1
        assert torch.all(foreground[:pad_top, :] == 0)
        assert torch.all(foreground[pad_top + new_height :, :] == 0)
    if new_width < image_size:
        trailing = image_size - new_width - pad_left
        assert abs(trailing - pad_left) <= 1
        assert torch.all(foreground[:, :pad_left] == 0)
        assert torch.all(foreground[:, pad_left + new_width :] == 0)


def test_resize_keeps_mask_binary() -> None:
    transform = SegmentationTransform(image_size=16)
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:25, 5:25] = 1
    out = transform(image, mask)
    assert out["mask"].shape == (1, 16, 16)
    assert torch.all((out["mask"] == 0) | (out["mask"] == 1))
