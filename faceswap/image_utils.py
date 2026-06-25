"""Image loading, saving, and preprocessing utilities."""

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from faceswap.config import SUPPORTED_IMAGE_EXTENSIONS
from faceswap.validation import validate_image_array, clamp_region


def validate_image_path(path: str) -> tuple[bool, str]:
    """Validate that a path points to a supported image file.

    Returns:
        Tuple of (is_valid, error_message).
    """
    if not path:
        return False, "Image path is empty"
    p = Path(path)
    if not p.exists():
        return False, f"File does not exist: {path}"
    if not p.is_file():
        return False, f"Path is not a file: {path}"
    if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        return False, (
            f"Unsupported image format '{p.suffix}'. "
            f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    return True, ""


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as a BGR numpy array.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file is not a valid image.
    """
    valid, msg = validate_image_path(path)
    if not valid:
        if "does not exist" in msg:
            raise FileNotFoundError(msg)
        raise ValueError(msg)

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def save_image(
    image: np.ndarray,
    path: str,
    quality: int = 95,
) -> str:
    """Save a numpy array as an image to disk.

    Returns:
        The absolute path of the saved file.

    Raises:
        ValueError: If the image array is invalid or path extension is unsupported.
        OSError: If the write fails.
    """
    validate_image_array(image, min_ndim=2, max_ndim=3)

    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported output format '{ext}'. "
            f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    p.parent.mkdir(parents=True, exist_ok=True)

    params = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, (100 - quality) // 11))]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]

    success = cv2.imwrite(str(p), image, params)
    if not success:
        raise OSError(f"Failed to write image to {path}")
    return str(p.resolve())


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    max_dimension: Optional[int] = None,
) -> np.ndarray:
    """Resize an image, preserving aspect ratio when only one dimension is given.

    Args:
        image: Input image array.
        width: Target width (optional).
        height: Target height (optional).
        max_dimension: Maximum size for the larger dimension (optional).

    Returns:
        Resized image array.

    Raises:
        ValueError: If no dimensions specified or image is invalid.
    """
    validate_image_array(image, min_ndim=2)

    h, w = image.shape[:2]

    if max_dimension is not None:
        if max(h, w) <= max_dimension:
            return image.copy()
        scale = max_dimension / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
    elif width is not None and height is not None:
        new_w, new_h = width, height
    elif width is not None:
        scale = width / w
        new_w = width
        new_h = int(h * scale)
    elif height is not None:
        scale = height / h
        new_h = height
        new_w = int(w * scale)
    else:
        raise ValueError("At least one of width, height, or max_dimension must be specified")

    interpolation = cv2.INTER_AREA if new_w < w or new_h < h else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def convert_color_space(image: np.ndarray, conversion: str) -> np.ndarray:
    """Convert image color space.

    Args:
        image: Input image.
        conversion: One of 'bgr2rgb', 'rgb2bgr', 'bgr2gray', 'gray2bgr'.

    Returns:
        Converted image.
    """
    conversions = {
        "bgr2rgb": cv2.COLOR_BGR2RGB,
        "rgb2bgr": cv2.COLOR_RGB2BGR,
        "bgr2gray": cv2.COLOR_BGR2GRAY,
        "gray2bgr": cv2.COLOR_GRAY2BGR,
    }
    if conversion not in conversions:
        raise ValueError(f"Unknown conversion '{conversion}'. Supported: {list(conversions)}")
    return cv2.cvtColor(image, conversions[conversion])


def crop_region(
    image: np.ndarray, x: int, y: int, width: int, height: int
) -> np.ndarray:
    """Crop a rectangular region from an image.

    Coordinates are clamped to image bounds.

    Returns:
        Cropped image region.
    """
    validate_image_array(image, min_ndim=2)

    h, w = image.shape[:2]
    region = clamp_region(w, h, x, y, width, height)

    if region.is_empty:
        raise ValueError("Crop region is empty after clamping to image bounds")

    return image[region.y1:region.y2, region.x1:region.x2].copy()
