import numpy as np
import pytest
import torch
from PIL import Image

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


def test_pil_and_numpy_inputs_are_equivalent() -> None:
    """A no-augmentation transform yields identical tensors for PIL and equivalent NumPy inputs."""
    transform = SegmentationTransform(image_size=24)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[5:20, 8:30] = 255

    from_numpy = transform(image, mask)
    from_pil = transform(Image.fromarray(image, mode="RGB"), Image.fromarray(mask, mode="L"))

    assert torch.allclose(from_numpy["image"], from_pil["image"])
    assert torch.allclose(from_numpy["mask"], from_pil["mask"])


def test_augmentation_preserves_contracts() -> None:
    """With augmentation enabled and its stochastic branches forced to run, the output still
    satisfies the shape and binary-mask contracts."""
    image_size = 32
    transform = SegmentationTransform(
        image_size=image_size,
        enable_d4=True,
        rotate_limit=15.0,
        brightness_limit=0.2,
        contrast_limit=0.2,
    )
    image = np.zeros((40, 100, 3), dtype=np.uint8)  # non-square so D4/rotation geometry matters
    image[:, :, 0] = 200
    mask = np.zeros((40, 100), dtype=np.uint8)
    mask[10:30, 20:60] = 1

    # Seed the global legacy RNG (the augmentation source) so at least one geometric (D4/rotate)
    # and one photometric (brightness/contrast) branch actually executes; without this the
    # stochastic `< 0.5` gates could all skip and the test would only re-cover the no-aug path.
    np.random.seed(1)
    out = transform(image, mask)

    assert out["image"].shape == (3, image_size, image_size)
    assert out["mask"].shape == (1, image_size, image_size)
    assert torch.all((out["mask"] == 0) | (out["mask"] == 1))


def test_alignment_with_differing_image_and_mask_sizes() -> None:
    """When the image is supplied at a smaller (drafted) size than the mask, the mask foreground
    lands at the box predicted by mapping its corners through the shared resize geometry.

    The image and mask have different sizes *and* a slightly different aspect, with a non-integer
    resize scale, so the resize maps the mask with **per-axis** factors (new_w/mask_w, new_h/mask_h).
    Asserting the exact mapped bounding box (not just "inside, roughly top-right") would catch a
    subtle stretch/shift bug — e.g. mistakenly mapping through the image-derived scale.
    """
    image_size = 40
    transform = SegmentationTransform(image_size=image_size)

    mask_w, mask_h = 120, 80  # full-resolution mask (aspect 1.50)
    img_w, img_h = 71, 50  # smaller "drafted" image, aspect 1.42, non-integer scale to image_size
    mx0, mx1, my0, my1 = 80, 110, 8, 28  # asymmetric, off-center (top-right) foreground rectangle

    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    mask[my0:my1, mx0:mx1] = 255
    image = np.zeros((img_h, img_w, 3), dtype=np.uint8)

    out = transform(Image.fromarray(image, mode="RGB"), Image.fromarray(mask, mode="L"))

    # Target geometry is derived from the IMAGE; the mask is resized from its own coordinates onto
    # that target, so foreground corners map via (new_w / mask_w, new_h / mask_h) + pad offsets.
    scale = image_size / max(img_w, img_h)
    new_w = max(1, round(img_w * scale))
    new_h = max(1, round(img_h * scale))
    pad_left = (image_size - new_w) // 2
    pad_top = (image_size - new_h) // 2
    ex0 = pad_left + mx0 * new_w / mask_w
    ex1 = pad_left + mx1 * new_w / mask_w
    ey0 = pad_top + my0 * new_h / mask_h
    ey1 = pad_top + my1 * new_h / mask_h

    foreground = out["mask"][0]
    ys, xs = torch.where(foreground > 0.5)
    assert ys.numel() > 0
    # Bounding box matches the per-axis mapped corners within 1px (nearest-neighbor rounding).
    # +1 converts the inclusive max pixel index to an exclusive upper bound to compare with ex1/ey1.
    assert abs(int(xs.min()) - ex0) <= 1
    assert abs((int(xs.max()) + 1) - ex1) <= 1
    assert abs(int(ys.min()) - ey0) <= 1
    assert abs((int(ys.max()) + 1) - ey1) <= 1
    # Sanity: genuinely off-center (top-right), not centered or filling the content rectangle.
    assert xs.float().mean() > pad_left + new_w / 2
    assert ys.float().mean() < pad_top + new_h / 2
