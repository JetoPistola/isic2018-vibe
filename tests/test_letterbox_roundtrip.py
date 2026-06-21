"""Property-based tests for the letterbox geometry and its inverse mapping.

``letterbox_geometry`` (the forward resize+pad geometry) and
``ensemble_test._to_original_resolution`` (the inverse used to score predictions at the
original resolution) must stay mutually consistent across arbitrary input sizes — this is the
single place a silent scoring bug is most likely to hide. These tests fuzz the geometry over a
wide range of original sizes and ``image_size`` values and assert the invariants the inverse
mapping relies on.
"""

from __future__ import annotations

import torch
from hypothesis import given
from hypothesis import strategies as st

from isic2018.data.transforms import letterbox_geometry
from isic2018.ensemble_test import _to_original_resolution  # pyright: ignore[reportPrivateUsage]

_dims = st.integers(min_value=1, max_value=4000)
_sizes = st.integers(min_value=8, max_value=1024)


@given(orig_w=_dims, orig_h=_dims, image_size=_sizes)
def test_letterbox_content_box_fits_inside_canvas(orig_w: int, orig_h: int, image_size: int) -> None:
    """The padded content box never exceeds the square canvas, and padding is non-negative."""
    new_w, new_h, pad_left, pad_top = letterbox_geometry(orig_w, orig_h, image_size)

    assert 1 <= new_w <= image_size
    assert 1 <= new_h <= image_size
    assert pad_left >= 0
    assert pad_top >= 0
    assert pad_left + new_w <= image_size
    assert pad_top + new_h <= image_size


@given(orig_w=_dims, orig_h=_dims, image_size=_sizes)
def test_letterbox_preserves_longer_side(orig_w: int, orig_h: int, image_size: int) -> None:
    """The longer original side maps to ``image_size`` (subject to integer rounding)."""
    new_w, new_h, _pad_left, _pad_top = letterbox_geometry(orig_w, orig_h, image_size)

    longer = max(new_w, new_h)
    # Rounding can leave the longer side one pixel short of image_size for extreme ratios.
    assert image_size - 1 <= longer <= image_size


@given(
    orig_w=st.integers(min_value=1, max_value=512),
    orig_h=st.integers(min_value=1, max_value=512),
    image_size=st.integers(min_value=8, max_value=128),
)
def test_inverse_mapping_returns_original_resolution(orig_w: int, orig_h: int, image_size: int) -> None:
    """The inverse mapping crops the content box and resizes back to exactly ``(H, W)``."""
    geom = letterbox_geometry(orig_w, orig_h, image_size)
    grid = torch.zeros(1, 1, image_size, image_size)

    mapped = _to_original_resolution(grid, geom, (orig_h, orig_w))

    assert mapped.shape == (1, 1, orig_h, orig_w)
