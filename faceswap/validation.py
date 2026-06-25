"""Shared validation and geometry utilities for FaceSwapPro."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ClampedRegion:
    """Result of clamping a bounding box to image bounds."""

    x1: int
    y1: int
    x2: int
    y2: int
    src_x1: int
    src_y1: int
    src_x2: int
    src_y2: int

    @property
    def is_empty(self) -> bool:
        return self.x2 <= self.x1 or self.y2 <= self.y1


def validate_image_array(
    image,
    *,
    min_ndim: Optional[int] = None,
    max_ndim: Optional[int] = None,
) -> None:
    """Validate that an image is a non-None numpy array with acceptable dimensions.

    Args:
        image: The value to validate.
        min_ndim: Minimum number of dimensions required (e.g. 2 for spatial images).
        max_ndim: Maximum number of dimensions allowed (e.g. 3 for color images).

    Raises:
        ValueError: If validation fails.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a non-None numpy array")
    if min_ndim is not None and image.ndim < min_ndim:
        raise ValueError(f"image must be at least {min_ndim}D, got {image.ndim}D")
    if max_ndim is not None and image.ndim > max_ndim:
        raise ValueError(f"image must be at most {max_ndim}D, got {image.ndim}D")


def clamp_region(
    img_width: int,
    img_height: int,
    x: int,
    y: int,
    width: int,
    height: int,
) -> ClampedRegion:
    """Clamp a rectangular region to image bounds and compute source offsets.

    Given an image of size (img_width x img_height) and a region at (x, y) with
    the given width/height, returns the clamped coordinates in both the image
    and the source region coordinate spaces.

    Args:
        img_width: Width of the target image.
        img_height: Height of the target image.
        x: X coordinate of the region's top-left corner.
        y: Y coordinate of the region's top-left corner.
        width: Width of the region.
        height: Height of the region.

    Returns:
        A ClampedRegion with image-space coords (x1, y1, x2, y2) and
        source-space coords (src_x1, src_y1, src_x2, src_y2).
    """
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_width, x + width)
    y2 = min(img_height, y + height)

    src_x1 = x1 - x
    src_y1 = y1 - y
    src_x2 = src_x1 + (x2 - x1)
    src_y2 = src_y1 + (y2 - y1)

    return ClampedRegion(
        x1=x1, y1=y1, x2=x2, y2=y2,
        src_x1=src_x1, src_y1=src_y1, src_x2=src_x2, src_y2=src_y2,
    )
