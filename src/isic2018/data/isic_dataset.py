"""File-backed ISIC 2018 segmentation dataset reading images and masks from disk.

The output contract mirrors the synthetic dataset
(``{"image": [C, H, W], "mask": [1, H, W]}`` float tensors), so the data module, model,
loss, and metrics stay dataset-agnostic. Sample discovery pairs each ``<stem>.jpg`` image
with its ``<stem>_segmentation.png`` mask; the existing :class:`SegmentationTransform`
owns the resize/augment/normalize pipeline and the binary-mask contract (its ``> 0.5``
threshold already handles ``{0, 255}`` PNG masks).

Decoded PIL images are passed straight to the transform (no NumPy round-trip), so the transform
must accept PIL inputs. When ``decode_size`` is set, ``Image.draft`` requests a DCT-scaled JPEG
decode whose long side stays at least ``decode_size`` (the invariant that keeps the subsequent
aspect-preserving resize from upscaling), so large source JPEGs are decoded near the training
resolution instead of in full and then downscaled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

Transform = Callable[[Image.Image | np.ndarray, Image.Image | np.ndarray], dict[str, torch.Tensor]]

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
        transform: Required callable applied to ``(image, mask)`` PIL images that returns the
            final ``{"image", "mask"}`` tensors.
        decode_size: When set, the JPEG is decoded via ``Image.draft`` (a DCT-scaled decode hint)
            keeping its long side at least this value, so large source images are not decoded in
            full. ``None`` decodes at full resolution. Typically set to the training ``image_size``.
    """

    def __init__(
        self,
        samples: Sequence[tuple[Path, Path]],
        transform: Transform,
        decode_size: int | None = None,
    ) -> None:
        if decode_size is not None and decode_size <= 0:
            raise ValueError(f"decode_size must be positive, got {decode_size}")
        self.samples = list(samples)
        self.transform = transform
        self.decode_size = decode_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, mask_path = self.samples[index]
        # The transform is called inside the open-file scope: PIL images are lazy and tied to their
        # file handle, and draft only takes effect when the image is loaded (here, inside transform).
        with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
            if self.decode_size is not None:
                image_file.draft("RGB", (self.decode_size, self.decode_size))
            return self.transform(image_file, mask_file)
