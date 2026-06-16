"""Shared test fixtures."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_FIXTURE_SAMPLES = 12


@pytest.fixture
def isic_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny on-disk ISIC-like dataset and return ``(image_dir, mask_dir)``.

    Writes a handful of small JPG images and matching ``*_segmentation.png`` masks, plus a
    non-image ``ATTRIBUTION.txt`` that discovery must skip. Real ISIC data is git-ignored,
    so tests use this fixture instead.
    """
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    for i in range(_FIXTURE_SAMPLES):
        rng = np.random.default_rng(i)
        image = rng.integers(0, 256, size=(20, 24, 3), dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(image_dir / f"ISIC_{i:07d}.jpg")
        mask = np.zeros((20, 24), dtype=np.uint8)
        mask[5:15, 6:18] = 255  # a rectangular {0, 255} lesion, like real ISIC PNG masks
        Image.fromarray(mask, mode="L").save(mask_dir / f"ISIC_{i:07d}_segmentation.png")

    (image_dir / "ATTRIBUTION.txt").write_text("attribution")
    return image_dir, mask_dir
