"""Tests for faceswap.face_detection module."""

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from faceswap.config import DetectionConfig
from faceswap.face_detection import (
    FaceRect,
    HaarFaceDetector,
    _apply_nms,
    _filter_faces,
    draw_face_boxes,
)


# --- FaceRect ---


class TestFaceRect:
    def test_area(self):
        f = FaceRect(0, 0, 100, 200, 0.9)
        assert f.area == 20000

    def test_center(self):
        f = FaceRect(10, 20, 100, 200, 0.9)
        cx, cy = f.center
        assert cx == 60
        assert cy == 120

    def test_to_tuple(self):
        f = FaceRect(10, 20, 30, 40, 0.5)
        assert f.to_tuple() == (10, 20, 30, 40)

    def test_contains_point_inside(self):
        f = FaceRect(10, 10, 50, 50, 0.9)
        assert f.contains_point(35, 35) is True

    def test_contains_point_on_edge(self):
        f = FaceRect(10, 10, 50, 50, 0.9)
        assert f.contains_point(10, 10) is True
        assert f.contains_point(60, 60) is True

    def test_contains_point_outside(self):
        f = FaceRect(10, 10, 50, 50, 0.9)
        assert f.contains_point(5, 5) is False
        assert f.contains_point(100, 100) is False

    def test_iou_identical(self):
        f = FaceRect(0, 0, 100, 100, 0.9)
        assert f.iou(f) == pytest.approx(1.0)

    def test_iou_no_overlap(self):
        f1 = FaceRect(0, 0, 10, 10, 0.9)
        f2 = FaceRect(20, 20, 10, 10, 0.9)
        assert f1.iou(f2) == 0.0

    def test_iou_partial_overlap(self):
        f1 = FaceRect(0, 0, 10, 10, 0.9)
        f2 = FaceRect(5, 5, 10, 10, 0.9)
        # intersection = 5*5 = 25, union = 100 + 100 - 25 = 175
        assert f1.iou(f2) == pytest.approx(25 / 175)

    def test_iou_one_inside_other(self):
        f1 = FaceRect(0, 0, 100, 100, 0.9)
        f2 = FaceRect(10, 10, 20, 20, 0.9)
        intersection = 20 * 20
        union = 100 * 100 + 20 * 20 - intersection
        assert f1.iou(f2) == pytest.approx(intersection / union)

    def test_iou_zero_area(self):
        f1 = FaceRect(0, 0, 0, 0, 0.9)
        f2 = FaceRect(0, 0, 0, 0, 0.9)
        assert f1.iou(f2) == 0.0

    def test_iou_symmetry(self):
        f1 = FaceRect(0, 0, 50, 50, 0.9)
        f2 = FaceRect(25, 25, 50, 50, 0.8)
        assert f1.iou(f2) == pytest.approx(f2.iou(f1))


# --- _apply_nms ---


class TestApplyNms:
    def test_empty_list(self):
        assert _apply_nms([]) == []

    def test_single_face(self):
        faces = [FaceRect(0, 0, 50, 50, 0.9)]
        result = _apply_nms(faces)
        assert len(result) == 1

    def test_non_overlapping_faces_kept(self):
        faces = [
            FaceRect(0, 0, 50, 50, 0.9),
            FaceRect(100, 100, 50, 50, 0.8),
        ]
        result = _apply_nms(faces)
        assert len(result) == 2

    def test_overlapping_faces_suppressed(self):
        faces = [
            FaceRect(0, 0, 50, 50, 0.9),
            FaceRect(5, 5, 50, 50, 0.7),  # high overlap
        ]
        result = _apply_nms(faces, iou_threshold=0.3)
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_keeps_highest_confidence(self):
        faces = [
            FaceRect(0, 0, 50, 50, 0.5),
            FaceRect(2, 2, 50, 50, 0.95),
        ]
        result = _apply_nms(faces, iou_threshold=0.3)
        assert result[0].confidence == 0.95


# --- _filter_faces ---


class TestFilterFaces:
    def test_filters_by_confidence(self):
        config = DetectionConfig(confidence_threshold=0.5, min_face_size=20, max_faces=10)
        faces = [
            FaceRect(0, 0, 50, 50, 0.8),
            FaceRect(100, 100, 50, 50, 0.3),
        ]
        result = _filter_faces(faces, config)
        assert len(result) == 1
        assert result[0].confidence == 0.8

    def test_filters_by_size(self):
        config = DetectionConfig(confidence_threshold=0.0, min_face_size=30, max_faces=10)
        faces = [
            FaceRect(0, 0, 50, 50, 0.9),
            FaceRect(100, 100, 20, 20, 0.9),
        ]
        result = _filter_faces(faces, config)
        assert len(result) == 1
        assert result[0].width == 50

    def test_limits_count(self):
        config = DetectionConfig(confidence_threshold=0.0, min_face_size=20, max_faces=2)
        faces = [FaceRect(i * 100, 0, 50, 50, 0.9) for i in range(5)]
        result = _filter_faces(faces, config)
        assert len(result) == 2

    def test_sorts_by_area_descending(self):
        config = DetectionConfig(confidence_threshold=0.0, min_face_size=20, max_faces=10)
        faces = [
            FaceRect(0, 0, 30, 30, 0.9),
            FaceRect(100, 100, 80, 80, 0.9),
            FaceRect(200, 200, 50, 50, 0.9),
        ]
        result = _filter_faces(faces, config)
        assert result[0].width == 80
        assert result[1].width == 50
        assert result[2].width == 30

    def test_empty_input(self):
        config = DetectionConfig()
        assert _filter_faces([], config) == []

    def test_height_filter(self):
        config = DetectionConfig(confidence_threshold=0.0, min_face_size=30, max_faces=10)
        faces = [FaceRect(0, 0, 50, 15, 0.9)]  # height < min_face_size
        result = _filter_faces(faces, config)
        assert len(result) == 0


# --- HaarFaceDetector ---


class TestHaarFaceDetector:
    def test_constructor_loads_cascade(self):
        config = DetectionConfig()
        detector = HaarFaceDetector(config)
        assert detector._cascade is not None
        assert not detector._cascade.empty()

    def test_constructor_default_config(self):
        detector = HaarFaceDetector()
        assert detector.config.confidence_threshold == 0.5

    def test_detect_returns_list(self):
        detector = HaarFaceDetector()
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        result = detector.detect(img)
        assert isinstance(result, list)

    def test_detect_none_raises(self):
        detector = HaarFaceDetector()
        with pytest.raises(ValueError, match="non-None"):
            detector.detect(None)

    def test_detect_wrong_type_raises(self):
        detector = HaarFaceDetector()
        with pytest.raises(ValueError):
            detector.detect("not an image")

    @patch.object(cv2.CascadeClassifier, "detectMultiScale")
    def test_detect_with_mock_detections(self, mock_detect):
        mock_detect.return_value = np.array([
            [10, 20, 50, 50],
            [200, 200, 60, 60],
        ])
        detector = HaarFaceDetector(DetectionConfig(confidence_threshold=0.0))
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        result = detector.detect(img)
        assert len(result) == 2
        assert all(isinstance(f, FaceRect) for f in result)


# --- draw_face_boxes ---


class TestDrawFaceBoxes:
    def test_draws_on_copy(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        faces = [FaceRect(10, 10, 30, 30, 0.9)]
        result = draw_face_boxes(img, faces)
        assert not np.array_equal(result, img)

    def test_original_unchanged(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        original = img.copy()
        faces = [FaceRect(10, 10, 30, 30, 0.9)]
        draw_face_boxes(img, faces)
        np.testing.assert_array_equal(img, original)

    def test_empty_faces(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = draw_face_boxes(img, [])
        np.testing.assert_array_equal(result, img)

    def test_custom_color(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        faces = [FaceRect(10, 10, 30, 30, 0.9)]
        result = draw_face_boxes(img, faces, color=(255, 0, 0))
        # The drawn rectangle should contain blue pixels (BGR)
        assert np.any(result[:, :, 0] == 255)

    def test_no_confidence_label(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        faces = [FaceRect(10, 20, 30, 30, 0.9)]
        result = draw_face_boxes(img, faces, show_confidence=False)
        assert result is not None
