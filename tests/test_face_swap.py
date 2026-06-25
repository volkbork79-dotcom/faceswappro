"""Tests for faceswap.face_swap module."""

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from faceswap.config import AppConfig, DetectionConfig, OutputConfig
from faceswap.face_detection import FaceRect
from faceswap.face_swap import (
    FaceSwapper,
    SwapResult,
    align_face_region,
    blend_faces,
    color_correct,
    create_face_mask,
)


# --- SwapResult ---


class TestSwapResult:
    def test_success_when_swapped(self):
        r = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=1,
            target_faces_count=1,
            swapped_count=1,
        )
        assert r.success is True

    def test_not_success_when_no_swap(self):
        r = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=0,
            target_faces_count=1,
            swapped_count=0,
        )
        assert r.success is False

    def test_output_path_default_none(self):
        r = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=1,
            target_faces_count=1,
            swapped_count=1,
        )
        assert r.output_path is None


# --- create_face_mask ---


class TestCreateFaceMask:
    def test_shape_matches(self):
        face = FaceRect(0, 0, 50, 60, 0.9)
        mask = create_face_mask((60, 50), face)
        assert mask.shape == (60, 50)

    def test_dtype_float32(self):
        face = FaceRect(0, 0, 50, 50, 0.9)
        mask = create_face_mask((50, 50), face)
        assert mask.dtype == np.float32

    def test_values_in_range(self):
        face = FaceRect(0, 0, 50, 50, 0.9)
        mask = create_face_mask((50, 50), face)
        assert mask.min() >= 0.0
        assert mask.max() <= 1.0 + 1e-6

    def test_center_is_nonzero(self):
        face = FaceRect(0, 0, 50, 50, 0.9)
        mask = create_face_mask((50, 50), face)
        assert mask[25, 25] > 0.0

    def test_no_feather(self):
        face = FaceRect(0, 0, 50, 50, 0.9)
        mask = create_face_mask((50, 50), face, feather=0)
        # Without feathering, values should be binary-ish (0 or 1)
        unique = np.unique(mask)
        assert 0.0 in unique
        assert 1.0 in unique

    def test_large_feather(self):
        face = FaceRect(0, 0, 50, 50, 0.9)
        mask = create_face_mask((50, 50), face, feather=31)
        assert mask.min() >= 0.0
        assert mask.max() <= 1.0 + 1e-6


# --- align_face_region ---


class TestAlignFaceRegion:
    def test_output_matches_target_size(self):
        src = np.zeros((50, 50, 3), dtype=np.uint8)
        src_rect = FaceRect(0, 0, 50, 50, 0.9)
        tgt_rect = FaceRect(0, 0, 80, 100, 0.9)
        result = align_face_region(src, src_rect, tgt_rect)
        assert result.shape[:2] == (100, 80)

    def test_downscale(self):
        src = np.zeros((100, 100, 3), dtype=np.uint8)
        src_rect = FaceRect(0, 0, 100, 100, 0.9)
        tgt_rect = FaceRect(0, 0, 30, 30, 0.9)
        result = align_face_region(src, src_rect, tgt_rect)
        assert result.shape[:2] == (30, 30)

    def test_preserves_channels(self):
        src = np.zeros((50, 50, 3), dtype=np.uint8)
        src_rect = FaceRect(0, 0, 50, 50, 0.9)
        tgt_rect = FaceRect(0, 0, 60, 60, 0.9)
        result = align_face_region(src, src_rect, tgt_rect)
        assert result.shape[2] == 3


# --- blend_faces ---


class TestBlendFaces:
    def test_returns_copy(self):
        target = np.zeros((100, 100, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 255
        rect = FaceRect(10, 10, 50, 50, 0.9)
        mask = np.ones((50, 50), dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        assert not np.array_equal(result, target)

    def test_full_mask_replaces_region(self):
        target = np.zeros((100, 100, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 200
        rect = FaceRect(0, 0, 50, 50, 0.9)
        mask = np.ones((50, 50), dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        np.testing.assert_array_equal(result[:50, :50], 200)

    def test_zero_mask_preserves_target(self):
        target = np.ones((100, 100, 3), dtype=np.uint8) * 128
        face = np.ones((50, 50, 3), dtype=np.uint8) * 255
        rect = FaceRect(0, 0, 50, 50, 0.9)
        mask = np.zeros((50, 50), dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        np.testing.assert_array_equal(result[:50, :50], 128)

    def test_clamps_to_image_bounds(self):
        target = np.zeros((100, 100, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 200
        rect = FaceRect(80, 80, 50, 50, 0.9)
        mask = np.ones((50, 50), dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        # Should not crash, and the visible portion should be blended
        assert result.shape == target.shape

    def test_fully_out_of_bounds_returns_copy(self):
        target = np.zeros((100, 100, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 200
        rect = FaceRect(200, 200, 50, 50, 0.9)
        mask = np.ones((50, 50), dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        np.testing.assert_array_equal(result, target)

    def test_half_mask_blends(self):
        target = np.zeros((100, 100, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 200
        rect = FaceRect(0, 0, 50, 50, 0.9)
        mask = np.full((50, 50), 0.5, dtype=np.float32)
        result = blend_faces(target, face, rect, mask)
        # Should be ~100
        assert 90 <= result[25, 25, 0] <= 110


# --- color_correct ---


class TestColorCorrect:
    def test_output_shape_matches(self):
        src = np.random.randint(50, 200, (50, 50, 3), dtype=np.uint8)
        tgt = np.random.randint(50, 200, (50, 50, 3), dtype=np.uint8)
        result = color_correct(src, tgt)
        assert result.shape == src.shape

    def test_empty_source_returns_source(self):
        src = np.empty((0, 50, 3), dtype=np.uint8)
        tgt = np.ones((50, 50, 3), dtype=np.uint8) * 128
        result = color_correct(src, tgt)
        np.testing.assert_array_equal(result, src)

    def test_empty_target_returns_source(self):
        src = np.ones((50, 50, 3), dtype=np.uint8) * 128
        tgt = np.empty((0, 50, 3), dtype=np.uint8)
        result = color_correct(src, tgt)
        np.testing.assert_array_equal(result, src)

    def test_identical_images_similar_output(self):
        img = np.random.randint(50, 200, (50, 50, 3), dtype=np.uint8)
        result = color_correct(img.copy(), img.copy())
        # Result should be similar to the input (same mean/std)
        assert result.shape == img.shape
        assert abs(int(result.mean()) - int(img.mean())) < 5

    def test_dtype_uint8(self):
        src = np.random.randint(50, 200, (30, 30, 3), dtype=np.uint8)
        tgt = np.random.randint(50, 200, (30, 30, 3), dtype=np.uint8)
        result = color_correct(src, tgt)
        assert result.dtype == np.uint8

    def test_uniform_source_no_crash(self):
        src = np.ones((30, 30, 3), dtype=np.uint8) * 100
        tgt = np.random.randint(50, 200, (30, 30, 3), dtype=np.uint8)
        result = color_correct(src, tgt)
        assert result.shape == src.shape


# --- FaceSwapper ---


class TestFaceSwapper:
    def test_constructor_default_config(self):
        swapper = FaceSwapper()
        assert swapper.config is not None
        assert swapper._detector is not None

    def test_constructor_custom_config(self):
        config = AppConfig(
            detection=DetectionConfig(confidence_threshold=0.8),
            dry_run=True,
        )
        swapper = FaceSwapper(config)
        assert swapper.config.detection.confidence_threshold == 0.8
        assert swapper.config.dry_run is True

    @patch("faceswap.face_swap.load_image")
    @patch("faceswap.face_swap.save_image")
    @patch.object(
        FaceSwapper,
        "_FaceSwapper__init_detector",
        return_value=None,
        create=True,
    )
    def test_swap_no_source_faces(self, *_):
        config = AppConfig(dry_run=True)
        swapper = FaceSwapper(config)
        source_img = np.zeros((100, 100, 3), dtype=np.uint8)
        target_img = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch("faceswap.face_swap.load_image", side_effect=[source_img, target_img]):
            with patch.object(swapper._detector, "detect", return_value=[]):
                result = swapper.swap_faces("src.png", "tgt.png")

        assert result.source_faces_count == 0
        assert result.swapped_count == 0
        assert result.success is False

    @patch("faceswap.face_swap.load_image")
    @patch("faceswap.face_swap.save_image")
    def test_swap_no_target_faces(self, mock_save, mock_load):
        config = AppConfig(dry_run=True)
        swapper = FaceSwapper(config)

        source_img = np.zeros((100, 100, 3), dtype=np.uint8)
        target_img = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_load.side_effect = [source_img, target_img]

        source_faces = [FaceRect(10, 10, 50, 50, 0.9)]
        with patch.object(
            swapper._detector, "detect", side_effect=[source_faces, []]
        ):
            result = swapper.swap_faces("src.png", "tgt.png")

        assert result.source_faces_count == 1
        assert result.target_faces_count == 0
        assert result.swapped_count == 0
        assert result.success is False

    @patch("faceswap.face_swap.load_image")
    @patch("faceswap.face_swap.save_image")
    def test_swap_successful(self, mock_save, mock_load):
        config = AppConfig(dry_run=True)
        swapper = FaceSwapper(config)

        source_img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
        target_img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
        mock_load.side_effect = [source_img, target_img]

        source_faces = [FaceRect(30, 30, 60, 60, 0.9)]
        target_faces = [FaceRect(50, 50, 70, 70, 0.85)]
        with patch.object(
            swapper._detector, "detect", side_effect=[source_faces, target_faces]
        ):
            result = swapper.swap_faces("src.png", "tgt.png")

        assert result.source_faces_count == 1
        assert result.target_faces_count == 1
        assert result.swapped_count == 1
        assert result.success is True

    @patch("faceswap.face_swap.load_image")
    @patch("faceswap.face_swap.save_image")
    def test_swap_saves_when_not_dry_run(self, mock_save, mock_load):
        config = AppConfig(dry_run=False)
        swapper = FaceSwapper(config)

        source_img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
        target_img = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
        mock_load.side_effect = [source_img, target_img]

        source_faces = [FaceRect(30, 30, 60, 60, 0.9)]
        target_faces = [FaceRect(50, 50, 70, 70, 0.85)]
        with patch.object(
            swapper._detector, "detect", side_effect=[source_faces, target_faces]
        ):
            result = swapper.swap_faces("src.png", "tgt.png", output_path="/tmp/out.png")

        mock_save.assert_called_once()
        assert result.output_path == "/tmp/out.png"

    @patch("faceswap.face_swap.load_image")
    @patch("faceswap.face_swap.save_image")
    def test_swap_multiple_target_faces(self, mock_save, mock_load):
        config = AppConfig(dry_run=True)
        swapper = FaceSwapper(config)

        source_img = np.random.randint(50, 200, (300, 300, 3), dtype=np.uint8)
        target_img = np.random.randint(50, 200, (300, 300, 3), dtype=np.uint8)
        mock_load.side_effect = [source_img, target_img]

        source_faces = [FaceRect(30, 30, 60, 60, 0.9)]
        target_faces = [
            FaceRect(10, 10, 50, 50, 0.9),
            FaceRect(150, 150, 60, 60, 0.85),
            FaceRect(220, 10, 40, 40, 0.8),
        ]
        with patch.object(
            swapper._detector, "detect", side_effect=[source_faces, target_faces]
        ):
            result = swapper.swap_faces("src.png", "tgt.png")

        assert result.swapped_count == 3
        assert result.success is True
