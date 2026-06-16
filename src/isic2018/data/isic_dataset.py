"""File-backed ISIC 2018 segmentation dataset reading images and masks from disk.

The output contract mirrors the synthetic dataset
(``{"image": [C, H, W], "mask": [1, H, W]}`` float tensors), so the data module, model,
loss, and metrics stay dataset-agnostic. Sample discovery pairs each ``<stem>.jpg`` image
with its ``<stem>_segmentation.png`` mask; the existing :class:`SegmentationTransform`
owns the HWC-uint8 → tensor conversion and the binary-mask contract (its ``> 0.5``
threshold already handles ``{0, 255}`` PNG masks).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

Transform = Callable[[np.ndarray, np.ndarray], dict[str, torch.Tensor]]

_MASK_SUFFIX = "_segmentation.png"


def list_isic_samples(image_dir: str | Path, mask_dir: str | Path) -> list[tuple[Path, Path]]:
    """Discover ``(image_path, mask_path)`` pairs for the ISIC training split.

    Images are the ``*.jpg`` files in ``image_dir``; each is paired with exactly
    ``<image_stem>_segmentation.png`` in ``mask_dir``. Non-image files (e.g.
    ``ATTRIBUTION.txt``) are ignored. Pairs are sorted by image stem for determinism.

    Raises:
        FileNotFoundError: if a directory is missing, an expected mask is absent, or no
            ``*.jpg`` images are found.
    """
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"ISIC image directory not found: {image_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"ISIC mask directory not found: {mask_dir}")

    samples: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.glob("*.jpg"), key=lambda p: p.stem):
        mask_path = mask_dir / f"{image_path.stem}{_MASK_SUFFIX}"
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Missing segmentation mask for image {image_path.name}: expected {mask_path}"
            )
        samples.append((image_path, mask_path))

    if not samples:
        raise FileNotFoundError(f"No '*.jpg' images found in {image_dir}")
    return samples


class ISICDataset(Dataset[dict[str, torch.Tensor]]):
    """Dataset over a fixed list of ``(image_path, mask_path)`` pairs.

    Args:
        samples: Image/mask path pairs (e.g. from :func:`list_isic_samples`, optionally
            subset to a cross-validation fold).
        transform: Required callable applied to ``(image_hwc_uint8, mask_hw_uint8)`` that
            returns the final ``{"image", "mask"}`` tensors.
    """

    def __init__(self, samples: Sequence[tuple[Path, Path]], transform: Transform) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as image_file:
            image = np.asarray(image_file.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as mask_file:
            mask = np.asarray(mask_file.convert("L"), dtype=np.uint8)
        return self.transform(image, mask)
