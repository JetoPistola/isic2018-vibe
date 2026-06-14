"""Synthetic skin-lesion dataset used to exercise the pipeline without real data.

``FakeISICDataset`` generates RGB images with one or more elliptical "lesion" blobs on a
textured background, plus a matching binary mask. Its output contract mirrors what a real
ISIC 2018 dataset would yield (``{"image": [C, H, W], "mask": [1, H, W]}`` float tensors),
so the data module, model, loss, and metrics are all dataset-agnostic. Swapping in a real
``Dataset`` later only requires matching this contract.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

Transform = Callable[[np.ndarray, np.ndarray], dict[str, torch.Tensor]]


class FakeISICDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic synthetic image/mask dataset.

    Each item is generated on the fly from a per-index seed derived from ``seed``, so items
    are reproducible and safe under multi-worker data loading (no shared RNG state).

    Args:
        length: Number of samples in the dataset.
        image_size: Side length of the generated square images (before transforms).
        num_classes: Number of foreground classes. Only binary (``1``) is supported here.
        seed: Base seed; item ``i`` uses ``seed + i``.
        transform: Optional callable applied to ``(image_hwc_uint8, mask_hw_uint8)`` that
            returns the final tensors. When ``None``, a minimal built-in conversion is used
            so the output contract still holds.
    """

    def __init__(
        self,
        length: int = 128,
        image_size: int = 384,
        num_classes: int = 1,
        seed: int = 0,
        transform: Transform | None = None,
    ) -> None:
        if num_classes != 1:
            raise ValueError(f"FakeISICDataset only supports binary masks (num_classes=1), got {num_classes}")
        self.length = length
        self.image_size = image_size
        self.num_classes = num_classes
        self.seed = seed
        self.transform = transform

    def __len__(self) -> int:
        return self.length

    def _generate(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Generate an ``(image_hwc_uint8, mask_hw_uint8)`` pair for ``index``."""
        rng = np.random.default_rng(self.seed + index)
        size = self.image_size

        # Textured background: smooth-ish noise with a per-image base color.
        base_color = rng.integers(60, 180, size=3)
        noise = rng.normal(0.0, 12.0, size=(size, size, 3))
        image = base_color[None, None, :].astype(np.float64) + noise

        yy, xx = np.mgrid[0:size, 0:size]
        mask = np.zeros((size, size), dtype=np.uint8)

        num_blobs = int(rng.integers(1, 4))
        for _ in range(num_blobs):
            cy = rng.uniform(0.25, 0.75) * size
            cx = rng.uniform(0.25, 0.75) * size
            ry = rng.uniform(0.1, 0.3) * size
            rx = rng.uniform(0.1, 0.3) * size
            ellipse = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
            mask[ellipse] = 1
            # Darken the lesion region so the image correlates with the mask.
            lesion_color = rng.integers(20, 90, size=3).astype(np.float64)
            image[ellipse] = lesion_color

        image_uint8 = np.clip(image, 0, 255).astype(np.uint8)
        return image_uint8, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, mask = self._generate(index)
        if self.transform is not None:
            return self.transform(image, mask)
        return self._default_to_tensors(image, mask)

    @staticmethod
    def _default_to_tensors(image: np.ndarray, mask: np.ndarray) -> dict[str, torch.Tensor]:
        """Minimal conversion used when no transform is supplied.

        HWC uint8 -> CHW float32 in ``[0, 1]``; HxW mask -> ``[1, H, W]`` float32 binary.
        """
        # torch.from_numpy is typed with an unknown ndarray parameter; the result is a Tensor.
        image_arr = torch.from_numpy(image)  # pyright: ignore[reportUnknownMemberType]
        mask_arr = torch.from_numpy(mask)  # pyright: ignore[reportUnknownMemberType]
        image_tensor = image_arr.permute(2, 0, 1).float() / 255.0
        mask_tensor = (mask_arr.unsqueeze(0).float() > 0.5).float()
        return {"image": image_tensor, "mask": mask_tensor}
