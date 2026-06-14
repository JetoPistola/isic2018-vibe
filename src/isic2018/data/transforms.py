"""Albumentations-based image/mask transforms for segmentation.

The transforms config group's ``_target_`` points at :class:`SegmentationTransform`,
which is configured with *plain scalar parameters* (image size, augmentation limits,
normalization statistics). The Albumentations ``Compose`` is constructed in Python so
that non-YAML-friendly arguments — notably OpenCV interpolation constants — live in code
rather than as magic integers in YAML.

The wrapper owns the binary-mask contract: regardless of the augmentation pipeline, every
sample comes out as a float CHW image tensor and a ``{0.0, 1.0}`` ``[1, H, W]`` mask tensor.
"""

from __future__ import annotations

from collections.abc import Sequence

import albumentations as A  # pyright: ignore[reportMissingTypeStubs]  # no stubs / py.typed
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2  # pyright: ignore[reportMissingTypeStubs]  # no stubs

# ImageNet statistics — sensible defaults because smp encoders are ImageNet-pretrained.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class SegmentationTransform:
    """Callable that augments an image/mask pair and returns float tensors.

    Built from plain parameters so it can be instantiated directly from Hydra YAML.
    ``__call__`` runs the Albumentations ``Compose`` (which ends in ``ToTensorV2``) and
    then enforces the mask contract in plain tensor code: shape ``[1, H, W]``, dtype
    ``float32``, values binarized to ``{0.0, 1.0}``.
    """

    def __init__(
        self,
        image_size: int = 384,
        *,
        enable_d4: bool = False,
        rotate_limit: float = 0.0,
        brightness_limit: float = 0.0,
        contrast_limit: float = 0.0,
        normalize_mean: Sequence[float] = IMAGENET_MEAN,
        normalize_std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        self.image_size = image_size
        self.enable_d4 = enable_d4
        self.rotate_limit = rotate_limit
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.normalize_mean = tuple(normalize_mean)
        self.normalize_std = tuple(normalize_std)
        self._compose = self._build_compose()

    def _build_compose(self) -> A.Compose:
        steps: list[A.BasicTransform] = []
        if self.enable_d4:
            # D4: the 8-element dihedral group (flips + 90-degree rotations).
            steps.append(A.D4(p=1.0))
        if self.rotate_limit > 0.0:
            # Mild rotation; nearest-neighbor on the mask keeps it binary.
            steps.append(
                A.Affine(
                    rotate=(-self.rotate_limit, self.rotate_limit),
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=0.5,
                )
            )
        if self.brightness_limit > 0.0 or self.contrast_limit > 0.0:
            steps.append(
                A.RandomBrightnessContrast(
                    brightness_limit=self.brightness_limit,
                    contrast_limit=self.contrast_limit,
                    p=0.5,
                )
            )
        steps.append(
            A.Resize(
                height=self.image_size,
                width=self.image_size,
                mask_interpolation=cv2.INTER_NEAREST,
            )
        )
        steps.append(A.Normalize(mean=self.normalize_mean, std=self.normalize_std))
        steps.append(ToTensorV2())
        # Compose types its transforms list invariantly; our list of BasicTransform
        # subclasses is correct at runtime.
        return A.Compose(steps)  # pyright: ignore[reportArgumentType]

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> dict[str, torch.Tensor]:
        """Apply the pipeline to an HWC uint8 image and an HxW mask.

        Returns a dict with ``image`` (``float32`` CHW) and ``mask`` (``float32``
        ``[1, H, W]`` binary) tensors.
        """
        result = self._compose(image=image, mask=mask)
        image_tensor = result["image"]
        mask_tensor = result["mask"]
        if not isinstance(image_tensor, torch.Tensor):  # pragma: no cover - defensive
            image_tensor = torch.as_tensor(image_tensor)
        if not isinstance(mask_tensor, torch.Tensor):  # pragma: no cover - defensive
            mask_tensor = torch.as_tensor(mask_tensor)
        return {"image": image_tensor.float(), "mask": _to_binary_mask(mask_tensor)}


def _to_binary_mask(mask: torch.Tensor) -> torch.Tensor:
    """Normalize a mask tensor to a binary ``float32`` tensor of shape ``[1, H, W]``."""
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    elif mask.ndim == 3 and mask.shape[0] != 1:
        # ToTensorV2 leaves an HxWxC mask as [H, W, C]; move/collapse to a single channel.
        mask = mask.permute(2, 0, 1)[:1]
    return (mask.float() > 0.5).float()
