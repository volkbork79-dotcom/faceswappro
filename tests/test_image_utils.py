"""Tests for faceswap.image_utils module."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from faceswap.image_utils import (
    convert_color_space,
    crop_region,
    load_image,
    resize_image,
    save_image,
    validate_image_path,
)


@pytest.fixture
def sample_bgr_image():
    """Create a small BGR test image."""
    return np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)


@pytest.fixture
def sample_gray_image():
    """Create a small grayscale test image."""
    return np.random.randint(0, 255, (100, 150), dtype=np.uint8)


@pytest.fixture
def saved_png(tmp_path, sample_bgr_image):
    """Save a sample image as PNG and return the path."""
    path = str(tmp_path / "test.png")
    cv2.imwrite(path, sample_bgr_image)
    return path


@pytest.fixture
def saved_jpg(tmp_path, sample_bgr_image):
    """Save a sample image as JPG and return the path."""
    path = str(tmp_path / "test.jpg")
    cv2.imwrite(path, sample_bgr_image)
    return path


# --- validate_image_path ---


class TestValidateImagePath:
    def test_valid_png(self, saved_png):
        valid, msg = validate_image_path(saved_png)
        assert valid is True
        assert msg == ""

    def test_valid_jpg(self, saved_jpg):
        valid, msg = validate_image_path(saved_jpg)
        assert valid is True
        assert msg == ""

    def test_empty_path(self):
        valid, msg = validate_image_path("")
        assert valid is False
        assert "empty" in msg.lower()

    def test_nonexistent_file(self):
        valid, msg = validate_image_path("/nonexistent/file.png")
        assert valid is False
        assert "does not exist" in msg

    def test_directory_path(self, tmp_path):
        valid, msg = validate_image_path(str(tmp_path))
        assert valid is False
        assert "not a file" in msg

    def test_unsupported_extension(self, tmp_path):
        path = tmp_path / "test.gif"
        path.touch()
        valid, msg = validate_image_path(str(path))
        assert valid is False
        assert "Unsupported" in msg

    def test_case_insensitive_extension(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "test.PNG")
        cv2.imwrite(path, sample_bgr_image)
        valid, msg = validate_image_path(path)
        assert valid is True


# --- load_image ---


class TestLoadImage:
    def test_load_png(self, saved_png):
        img = load_image(saved_png)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3
        assert img.shape[2] == 3

    def test_load_jpg(self, saved_jpg):
        img = load_image(saved_jpg)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3

    def test_load_nonexistent_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/photo.png")

    def test_load_unsupported_format_raises_value_error(self, tmp_path):
        path = tmp_path / "file.gif"
        path.touch()
        with pytest.raises(ValueError, match="Unsupported"):
            load_image(str(path))

    def test_load_corrupt_file_raises_value_error(self, tmp_path):
        path = tmp_path / "corrupt.png"
        path.write_bytes(b"not an image")
        with pytest.raises(ValueError, match="Failed to decode"):
            load_image(str(path))

    def test_load_empty_path_raises(self):
        with pytest.raises(ValueError):
            load_image("")


# --- save_image ---


class TestSaveImage:
    def test_save_png(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "out.png")
        result = save_image(sample_bgr_image, path)
        assert os.path.exists(result)
        reloaded = cv2.imread(result)
        assert reloaded is not None
        assert reloaded.shape == sample_bgr_image.shape

    def test_save_jpg_with_quality(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "out.jpg")
        result = save_image(sample_bgr_image, path, quality=50)
        assert os.path.exists(result)

    def test_save_creates_parent_dirs(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "a" / "b" / "out.png")
        result = save_image(sample_bgr_image, path)
        assert os.path.exists(result)

    def test_save_none_raises(self, tmp_path):
        with pytest.raises(ValueError, match="non-None"):
            save_image(None, str(tmp_path / "out.png"))

    def test_save_wrong_type_raises(self, tmp_path):
        with pytest.raises(ValueError):
            save_image("not an array", str(tmp_path / "out.png"))

    def test_save_1d_array_raises(self, tmp_path):
        with pytest.raises(ValueError, match="at least 2D"):
            save_image(np.zeros(10), str(tmp_path / "out.png"))

    def test_save_4d_array_raises(self, tmp_path):
        with pytest.raises(ValueError, match="at most 3D"):
            save_image(np.zeros((2, 2, 2, 2)), str(tmp_path / "out.png"))

    def test_save_unsupported_format_raises(self, tmp_path, sample_bgr_image):
        with pytest.raises(ValueError, match="Unsupported"):
            save_image(sample_bgr_image, str(tmp_path / "out.gif"))

    def test_save_grayscale(self, tmp_path, sample_gray_image):
        path = str(tmp_path / "gray.png")
        result = save_image(sample_gray_image, path)
        assert os.path.exists(result)

    def test_save_bmp(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "out.bmp")
        result = save_image(sample_bgr_image, path)
        assert os.path.exists(result)

    def test_save_webp(self, tmp_path, sample_bgr_image):
        path = str(tmp_path / "out.webp")
        result = save_image(sample_bgr_image, path)
        assert os.path.exists(result)


# --- resize_image ---


class TestResizeImage:
    def test_resize_width_only(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, width=75)
        assert result.shape[1] == 75
        # Aspect ratio preserved
        expected_h = int(100 * 75 / 150)
        assert result.shape[0] == expected_h

    def test_resize_height_only(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, height=50)
        assert result.shape[0] == 50
        expected_w = int(150 * 50 / 100)
        assert result.shape[1] == expected_w

    def test_resize_both_dimensions(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, width=200, height=200)
        assert result.shape[:2] == (200, 200)

    def test_resize_max_dimension_downscale(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, max_dimension=50)
        assert max(result.shape[:2]) <= 50

    def test_resize_max_dimension_no_upscale(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, max_dimension=500)
        assert result.shape == sample_bgr_image.shape

    def test_resize_no_args_raises(self, sample_bgr_image):
        with pytest.raises(ValueError, match="At least one"):
            resize_image(sample_bgr_image)

    def test_resize_none_image_raises(self):
        with pytest.raises(ValueError, match="non-None numpy array"):
            resize_image(None, width=50)

    def test_resize_1d_array_raises(self):
        with pytest.raises(ValueError, match="at least 2D"):
            resize_image(np.zeros(10), width=50)

    def test_resize_upscale(self, sample_bgr_image):
        result = resize_image(sample_bgr_image, width=300)
        assert result.shape[1] == 300


# --- convert_color_space ---


class TestConvertColorSpace:
    def test_bgr2rgb(self, sample_bgr_image):
        result = convert_color_space(sample_bgr_image, "bgr2rgb")
        assert result.shape == sample_bgr_image.shape
        # B and R channels should be swapped
        np.testing.assert_array_equal(result[:, :, 0], sample_bgr_image[:, :, 2])
        np.testing.assert_array_equal(result[:, :, 2], sample_bgr_image[:, :, 0])

    def test_rgb2bgr(self, sample_bgr_image):
        result = convert_color_space(sample_bgr_image, "rgb2bgr")
        assert result.shape == sample_bgr_image.shape

    def test_bgr2gray(self, sample_bgr_image):
        result = convert_color_space(sample_bgr_image, "bgr2gray")
        assert result.ndim == 2
        assert result.shape[:2] == sample_bgr_image.shape[:2]

    def test_gray2bgr(self, sample_gray_image):
        result = convert_color_space(sample_gray_image, "gray2bgr")
        assert result.ndim == 3
        assert result.shape[2] == 3

    def test_unknown_conversion_raises(self, sample_bgr_image):
        with pytest.raises(ValueError, match="Unknown conversion"):
            convert_color_space(sample_bgr_image, "bgr2hsv")

    def test_roundtrip_bgr_rgb(self, sample_bgr_image):
        rgb = convert_color_space(sample_bgr_image, "bgr2rgb")
        bgr = convert_color_space(rgb, "rgb2bgr")
        np.testing.assert_array_equal(bgr, sample_bgr_image)


# --- crop_region ---


class TestCropRegion:
    def test_crop_basic(self, sample_bgr_image):
        result = crop_region(sample_bgr_image, 10, 10, 50, 50)
        assert result.shape == (50, 50, 3)

    def test_crop_clamped_to_bounds(self, sample_bgr_image):
        # x+width exceeds image width (150)
        result = crop_region(sample_bgr_image, 130, 0, 100, 50)
        assert result.shape[1] == 20  # 150 - 130

    def test_crop_negative_coords_clamped(self, sample_bgr_image):
        result = crop_region(sample_bgr_image, -10, -10, 50, 50)
        assert result.shape == (40, 40, 3)

    def test_crop_empty_raises(self, sample_bgr_image):
        with pytest.raises(ValueError, match="empty"):
            crop_region(sample_bgr_image, 200, 200, 10, 10)

    def test_crop_none_image_raises(self):
        with pytest.raises(ValueError, match="non-None numpy array"):
            crop_region(None, 0, 0, 10, 10)

    def test_crop_returns_copy(self, sample_bgr_image):
        result = crop_region(sample_bgr_image, 0, 0, 10, 10)
        result[:] = 0
        assert not np.all(sample_bgr_image[:10, :10] == 0)

    def test_crop_full_image(self, sample_bgr_image):
        h, w = sample_bgr_image.shape[:2]
        result = crop_region(sample_bgr_image, 0, 0, w, h)
        np.testing.assert_array_equal(result, sample_bgr_image)

    def test_crop_grayscale(self, sample_gray_image):
        result = crop_region(sample_gray_image, 5, 5, 20, 20)
        assert result.shape == (20, 20)
