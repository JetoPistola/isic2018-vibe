"""PIL-based image/mask transforms for segmentation.

The transforms config group's ``_target_`` points at :class:`SegmentationTransform`,
which is configured with *plain scalar parameters* (image size, augmentation limits,
normalization statistics). The augmentation, letterbox resize, and tensor conversion are
implemented directly with Pillow and NumPy/torch so the pipeline carries no OpenCV or
Albumentations dependency.

Resizing preserves aspect ratio: the longer side is scaled to ``image_size`` and the shorter
side is center-padded to a square, so non-square inputs are letterboxed rather than stretched.

The pipeline runs as resize -> augment -> pad: the aspect-preserving resize happens first, then
augmentation runs on the (small) resized but *unpadded* content, and only then is the content
center-padded to a square. Augmenting unpadded content keeps photometric ops (brightness/contrast)
from acting on the padding border and keeps rotation operating on content with black corner-fill,
while making the augmentation work proportional to ``image_size`` rather than the source resolution.

Inputs may be either PIL images or HWC/​HxW NumPy ``uint8`` arrays; both are normalized to PIL in the
expected mode (``RGB`` for images, ``L`` for masks) at the top of ``__call__``, so the file-backed
dataset can hand decoded PIL images straight through without a NumPy round-trip.

The wrapper owns the binary-mask contract: regardless of the augmentation pipeline, every
sample comes out as a float CHW image tensor and a ``{0.0, 1.0}`` ``[1, H, W]`` mask tensor.

Augmentation randomness is drawn from NumPy's global legacy RNG (``np.random.*``) rather than a
fresh ``np.random.default_rng()`` so that augmentation is reproducible under the training
seeding path: ``train.py`` calls ``pl.seed_everything(cfg.seed, workers=True)``, which seeds the
global NumPy RNG and reseeds each DataLoader worker deterministically.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance

# ImageNet statistics — sensible defaults because smp encoders are ImageNet-pretrained.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def letterbox_geometry(orig_w: int, orig_h: int, image_size: int) -> tuple[int, int, int, int]:
    """Return ``(new_w, new_h, pad_left, pad_top)`` for the aspect-preserving letterbox.

    Encodes the exact resize + center-pad geometry :class:`SegmentationTransform` applies: the longer
    side is scaled to ``image_size`` (``new = max(1, round(dim * scale))``) and the result is centered
    on a square ``image_size`` canvas (``pad = (image_size - new) // 2``). Shared so the inverse
    mapping used to project predictions back to original resolution cannot drift from the forward
    transform.
    """
    scale = image_size / max(orig_w, orig_h)
    # max(1, ...) guards against extreme aspect ratios rounding the short side to 0.
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    pad_left = (image_size - new_w) // 2
    pad_top = (image_size - new_h) // 2
    return new_w, new_h, pad_left, pad_top


# The eight elements of the D4 dihedral group, expressed as PIL transpose operations.
# ``None`` is the identity; the rest cover the three 90-degree rotations, two flips, and two
# diagonal transposes.
_D4_OPS: tuple[Image.Transpose | None, ...] = (
    None,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
)


class SegmentationTransform:
    """Callable that augments an image/mask pair and returns float tensors.

    Built from plain parameters so it can be instantiated directly from Hydra YAML.
    ``__call__`` resizes to ``image_size`` preserving aspect ratio, applies optional augmentations
    to the unpadded content, center-pads to a square, and normalizes, then enforces the mask
    contract: shape ``[1, H, W]``, dtype ``float32``, values binarized to ``{0.0, 1.0}``.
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

    def __call__(
        self,
        image: Image.Image | np.ndarray,
        mask: Image.Image | np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Apply the pipeline to a PIL image/mask or an HWC uint8 image and HxW mask.

        Returns a dict with ``image`` (``float32`` CHW) and ``mask`` (``float32``
        ``[1, H, W]`` binary) tensors.
        """
        image_pil = _to_pil(image, "RGB")
        mask_pil = _to_pil(mask, "L")

        # resize -> augment -> pad: augment the unpadded content so photometric ops never touch the
        # padding border and rotation operates on content, at ~image_size cost rather than source.
        image_pil, mask_pil = self._resize(image_pil, mask_pil)
        image_pil, mask_pil = self._augment(image_pil, mask_pil)
        image_pil, mask_pil = self._pad(image_pil, mask_pil)

        return {"image": self._image_to_tensor(image_pil), "mask": _mask_to_binary_tensor(mask_pil)}

    def _augment(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Apply the configured augmentations to an image/mask pair (train-time only)."""
        if self.enable_d4:
            op = _D4_OPS[np.random.randint(len(_D4_OPS))]
            if op is not None:
                image = image.transpose(op)
                mask = mask.transpose(op)
        if self.rotate_limit > 0.0 and np.random.random() < 0.5:
            angle = float(np.random.uniform(-self.rotate_limit, self.rotate_limit))
            # expand=False keeps the spatial size fixed before letterboxing; corners fill with
            # 0 (background). Nearest on the mask keeps it binary.
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=0)
        if self.brightness_limit > 0.0 and np.random.random() < 0.5:
            factor = 1.0 + float(np.random.uniform(-self.brightness_limit, self.brightness_limit))
            image = ImageEnhance.Brightness(image).enhance(factor)
        if self.contrast_limit > 0.0 and np.random.random() < 0.5:
            factor = 1.0 + float(np.random.uniform(-self.contrast_limit, self.contrast_limit))
            image = ImageEnhance.Contrast(image).enhance(factor)
        return image, mask

    def _resize(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Resize image and mask preserving aspect ratio so the longer side is ``image_size``.

        The target geometry is derived from the *image* and applied to both, so image and mask land
        on a single shared grid even when their input sizes differ (e.g. a draft-decoded image
        against a full-resolution mask).
        """
        width, height = image.size
        # Geometry (incl. rounding) is shared with letterbox_geometry so the ensemble's
        # original-resolution inverse mapping matches this forward resize exactly.
        new_width, new_height, _pad_left, _pad_top = letterbox_geometry(width, height, self.image_size)

        image = image.resize((new_width, new_height), resample=Image.Resampling.BILINEAR)
        mask = mask.resize((new_width, new_height), resample=Image.Resampling.NEAREST)
        return image, mask

    def _pad(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Center-pad an already-resized image/mask onto a square ``image_size`` black canvas."""
        width, height = image.size
        pad_left = (self.image_size - width) // 2
        pad_top = (self.image_size - height) // 2

        image_canvas = Image.new("RGB", (self.image_size, self.image_size), color=0)
        mask_canvas = Image.new("L", (self.image_size, self.image_size), color=0)
        image_canvas.paste(image, (pad_left, pad_top))
        mask_canvas.paste(mask, (pad_left, pad_top))
        return image_canvas, mask_canvas

    def _image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        """Convert an RGB PIL image to a normalized ``float32`` CHW tensor."""
        array = np.asarray(image, dtype=np.float32) / 255.0
        # torch.from_numpy is typed with an unknown ndarray parameter; the result is a Tensor.
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()  # pyright: ignore[reportUnknownMemberType]
        mean = torch.tensor(self.normalize_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.normalize_std, dtype=torch.float32).view(3, 1, 1)
        return (tensor - mean) / std


def _to_pil(data: Image.Image | np.ndarray, mode: str) -> Image.Image:
    """Normalize a PIL image or HWC/HxW ``uint8`` array to a PIL image in ``mode``.

    A NumPy array is wrapped via ``Image.fromarray``; a PIL image is used as-is. In both cases the
    result is converted to ``mode`` (``RGB`` for images, ``L`` for masks), which also forces a lazy
    PIL image to load while its file handle is still open.
    """
    image = Image.fromarray(data) if isinstance(data, np.ndarray) else data
    return image.convert(mode)


def _mask_to_binary_tensor(mask: Image.Image) -> torch.Tensor:
    """Convert an ``L`` PIL mask to a binary ``float32`` tensor of shape ``[1, H, W]``.

    Thresholding at ``> 0.5`` treats any positive label as foreground, so it handles both
    ``{0, 1}`` masks (e.g. the synthetic dataset) and ``{0, 255}`` masks (e.g. ISIC PNGs).
    Nearest-neighbor resize/rotation keeps the mask in its discrete label set, so no
    intermediate values arise.
    """
    array = np.asarray(mask, dtype=np.float32)
    # torch.from_numpy is typed with an unknown ndarray parameter; the result is a Tensor.
    tensor = torch.from_numpy(array).unsqueeze(0)  # pyright: ignore[reportUnknownMemberType]
    return (tensor > 0.5).float()
