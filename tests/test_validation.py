"""Tests for faceswap.validation module."""

import numpy as np
import pytest

from faceswap.validation import ClampedRegion, clamp_region, validate_image_array


# --- validate_image_array ---


class TestValidateImageArray:
    def test_valid_2d_array(self):
        validate_image_array(np.zeros((10, 10)))

    def test_valid_3d_array(self):
        validate_image_array(np.zeros((10, 10, 3)))

    def test_none_raises(self):
        with pytest.raises(ValueError, match="non-None numpy array"):
            validate_image_array(None)

    def test_non_array_raises(self):
        with pytest.raises(ValueError, match="non-None numpy array"):
            validate_image_array("not an array")

    def test_list_raises(self):
        with pytest.raises(ValueError, match="non-None numpy array"):
            validate_image_array([[1, 2], [3, 4]])

    def test_min_ndim_passes(self):
        validate_image_array(np.zeros((5, 5, 3)), min_ndim=2)

    def test_min_ndim_fails(self):
        with pytest.raises(ValueError, match="at least 2D"):
            validate_image_array(np.zeros(10), min_ndim=2)

    def test_max_ndim_passes(self):
        validate_image_array(np.zeros((5, 5, 3)), max_ndim=3)

    def test_max_ndim_fails(self):
        with pytest.raises(ValueError, match="at most 3D"):
            validate_image_array(np.zeros((2, 2, 2, 2)), max_ndim=3)

    def test_both_ndim_constraints(self):
        validate_image_array(np.zeros((5, 5)), min_ndim=2, max_ndim=3)
        validate_image_array(np.zeros((5, 5, 3)), min_ndim=2, max_ndim=3)

    def test_both_ndim_constraints_fail_low(self):
        with pytest.raises(ValueError, match="at least 2D"):
            validate_image_array(np.zeros(10), min_ndim=2, max_ndim=3)

    def test_both_ndim_constraints_fail_high(self):
        with pytest.raises(ValueError, match="at most 3D"):
            validate_image_array(np.zeros((2, 2, 2, 2)), min_ndim=2, max_ndim=3)

    def test_no_ndim_constraint_allows_any(self):
        validate_image_array(np.zeros(5))
        validate_image_array(np.zeros((5, 5)))
        validate_image_array(np.zeros((5, 5, 5, 5)))


# --- clamp_region ---


class TestClampRegion:
    def test_fully_inside(self):
        region = clamp_region(100, 100, 10, 10, 30, 30)
        assert region.x1 == 10
        assert region.y1 == 10
        assert region.x2 == 40
        assert region.y2 == 40
        assert region.src_x1 == 0
        assert region.src_y1 == 0
        assert region.src_x2 == 30
        assert region.src_y2 == 30
        assert not region.is_empty

    def test_partially_outside_right(self):
        region = clamp_region(100, 100, 80, 10, 50, 30)
        assert region.x1 == 80
        assert region.x2 == 100
        assert region.src_x1 == 0
        assert region.src_x2 == 20
        assert not region.is_empty

    def test_partially_outside_bottom(self):
        region = clamp_region(100, 100, 10, 80, 30, 50)
        assert region.y1 == 80
        assert region.y2 == 100
        assert region.src_y1 == 0
        assert region.src_y2 == 20
        assert not region.is_empty

    def test_partially_outside_left(self):
        region = clamp_region(100, 100, -10, 10, 30, 30)
        assert region.x1 == 0
        assert region.x2 == 20
        assert region.src_x1 == 10
        assert region.src_x2 == 30
        assert not region.is_empty

    def test_partially_outside_top(self):
        region = clamp_region(100, 100, 10, -10, 30, 30)
        assert region.y1 == 0
        assert region.y2 == 20
        assert region.src_y1 == 10
        assert region.src_y2 == 30
        assert not region.is_empty

    def test_fully_outside(self):
        region = clamp_region(100, 100, 200, 200, 50, 50)
        assert region.is_empty

    def test_zero_size(self):
        region = clamp_region(100, 100, 50, 50, 0, 0)
        assert region.is_empty

    def test_exact_image_size(self):
        region = clamp_region(100, 100, 0, 0, 100, 100)
        assert region.x1 == 0
        assert region.y1 == 0
        assert region.x2 == 100
        assert region.y2 == 100
        assert not region.is_empty


# --- ClampedRegion ---


class TestClampedRegion:
    def test_is_empty_true(self):
        r = ClampedRegion(x1=5, y1=5, x2=5, y2=10, src_x1=0, src_y1=0, src_x2=0, src_y2=5)
        assert r.is_empty

    def test_is_empty_false(self):
        r = ClampedRegion(x1=0, y1=0, x2=10, y2=10, src_x1=0, src_y1=0, src_x2=10, src_y2=10)
        assert not r.is_empty

    def test_is_empty_y_equal(self):
        r = ClampedRegion(x1=0, y1=5, x2=10, y2=5, src_x1=0, src_y1=0, src_x2=10, src_y2=0)
        assert r.is_empty
