"""Tests for faceswap.config module."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from faceswap.config import (
    AppConfig,
    DetectionConfig,
    OutputConfig,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_OUTPUT_QUALITY,
    MIN_FACE_SIZE,
    MAX_FACE_SIZE,
    SUPPORTED_IMAGE_EXTENSIONS,
)


# --- DetectionConfig ---


class TestDetectionConfig:
    def test_defaults(self):
        cfg = DetectionConfig()
        assert cfg.confidence_threshold == DEFAULT_CONFIDENCE_THRESHOLD
        assert cfg.min_face_size == MIN_FACE_SIZE
        assert cfg.max_faces == 10

    def test_validate_valid(self):
        cfg = DetectionConfig(confidence_threshold=0.7, min_face_size=30, max_faces=5)
        assert cfg.validate() == []

    def test_validate_boundary_values(self):
        assert DetectionConfig(confidence_threshold=0.0).validate() == []
        assert DetectionConfig(confidence_threshold=1.0).validate() == []
        assert DetectionConfig(min_face_size=MIN_FACE_SIZE).validate() == []
        assert DetectionConfig(min_face_size=MAX_FACE_SIZE).validate() == []
        assert DetectionConfig(max_faces=1).validate() == []

    def test_validate_confidence_too_low(self):
        cfg = DetectionConfig(confidence_threshold=-0.1)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "confidence_threshold" in errors[0]

    def test_validate_confidence_too_high(self):
        cfg = DetectionConfig(confidence_threshold=1.5)
        errors = cfg.validate()
        assert len(errors) == 1
        assert "confidence_threshold" in errors[0]

    def test_validate_min_face_too_small(self):
        cfg = DetectionConfig(min_face_size=5)
        errors = cfg.validate()
        assert any("min_face_size" in e for e in errors)

    def test_validate_min_face_too_large(self):
        cfg = DetectionConfig(min_face_size=MAX_FACE_SIZE + 1)
        errors = cfg.validate()
        assert any("min_face_size" in e for e in errors)

    def test_validate_max_faces_zero(self):
        cfg = DetectionConfig(max_faces=0)
        errors = cfg.validate()
        assert any("max_faces" in e for e in errors)

    def test_validate_max_faces_negative(self):
        cfg = DetectionConfig(max_faces=-1)
        errors = cfg.validate()
        assert any("max_faces" in e for e in errors)

    def test_validate_multiple_errors(self):
        cfg = DetectionConfig(confidence_threshold=2.0, min_face_size=1, max_faces=0)
        errors = cfg.validate()
        assert len(errors) == 3


# --- OutputConfig ---


class TestOutputConfig:
    def test_defaults(self):
        cfg = OutputConfig()
        assert cfg.format == DEFAULT_OUTPUT_FORMAT
        assert cfg.quality == DEFAULT_OUTPUT_QUALITY
        assert cfg.output_dir is None
        assert cfg.prefix == "swapped_"

    def test_validate_valid(self):
        cfg = OutputConfig(format="jpg", quality=80, output_dir="/tmp/out")
        assert cfg.validate() == []

    def test_validate_invalid_format(self):
        cfg = OutputConfig(format="gif")
        errors = cfg.validate()
        assert len(errors) == 1
        assert "format" in errors[0]

    def test_validate_quality_too_low(self):
        cfg = OutputConfig(quality=0)
        errors = cfg.validate()
        assert any("quality" in e for e in errors)

    def test_validate_quality_too_high(self):
        cfg = OutputConfig(quality=101)
        errors = cfg.validate()
        assert any("quality" in e for e in errors)

    def test_validate_quality_boundaries(self):
        assert OutputConfig(quality=1).validate() == []
        assert OutputConfig(quality=100).validate() == []

    def test_validate_relative_output_dir(self):
        cfg = OutputConfig(output_dir="relative/path")
        errors = cfg.validate()
        assert any("output_dir" in e for e in errors)

    def test_validate_absolute_output_dir(self):
        cfg = OutputConfig(output_dir="/absolute/path")
        assert cfg.validate() == []

    def test_get_output_path_default_dir(self):
        cfg = OutputConfig(format="png", prefix="swapped_")
        result = cfg.get_output_path("/images/photo.jpg")
        assert result == "/images/swapped_photo.png"

    def test_get_output_path_custom_dir(self):
        cfg = OutputConfig(format="jpg", prefix="out_", output_dir="/output")
        result = cfg.get_output_path("/images/photo.png")
        assert result == "/output/out_photo.jpg"

    def test_get_output_path_no_prefix(self):
        cfg = OutputConfig(format="png", prefix="")
        result = cfg.get_output_path("/images/photo.jpg")
        assert result == "/images/photo.png"

    def test_validate_all_supported_formats(self):
        for fmt in ("png", "jpg", "jpeg", "bmp", "tiff", "webp"):
            cfg = OutputConfig(format=fmt)
            assert cfg.validate() == [], f"Format {fmt} should be valid"


# --- AppConfig ---


class TestAppConfig:
    def test_defaults(self):
        cfg = AppConfig()
        assert isinstance(cfg.detection, DetectionConfig)
        assert isinstance(cfg.output, OutputConfig)
        assert cfg.verbose is False
        assert cfg.dry_run is False

    def test_validate_delegates(self):
        cfg = AppConfig(
            detection=DetectionConfig(confidence_threshold=-1),
            output=OutputConfig(quality=200),
        )
        errors = cfg.validate()
        assert len(errors) >= 2

    def test_validate_valid(self):
        cfg = AppConfig()
        assert cfg.validate() == []

    def test_to_dict(self):
        cfg = AppConfig(verbose=True, dry_run=True)
        d = cfg.to_dict()
        assert d["verbose"] is True
        assert d["dry_run"] is True
        assert "detection" in d
        assert "output" in d
        assert d["detection"]["confidence_threshold"] == DEFAULT_CONFIDENCE_THRESHOLD

    def test_from_dict_full(self):
        data = {
            "detection": {"confidence_threshold": 0.8, "min_face_size": 40, "max_faces": 3},
            "output": {"format": "jpg", "quality": 80, "output_dir": None, "prefix": "test_"},
            "verbose": True,
            "dry_run": True,
        }
        cfg = AppConfig.from_dict(data)
        assert cfg.detection.confidence_threshold == 0.8
        assert cfg.detection.min_face_size == 40
        assert cfg.output.format == "jpg"
        assert cfg.output.prefix == "test_"
        assert cfg.verbose is True
        assert cfg.dry_run is True

    def test_from_dict_partial(self):
        data = {"verbose": True}
        cfg = AppConfig.from_dict(data)
        assert cfg.verbose is True
        assert cfg.detection.confidence_threshold == DEFAULT_CONFIDENCE_THRESHOLD

    def test_from_dict_empty(self):
        cfg = AppConfig.from_dict({})
        assert cfg.verbose is False
        assert cfg.detection.confidence_threshold == DEFAULT_CONFIDENCE_THRESHOLD

    def test_roundtrip_dict(self):
        original = AppConfig(
            detection=DetectionConfig(confidence_threshold=0.9, min_face_size=50),
            output=OutputConfig(format="jpg", quality=75),
            verbose=True,
        )
        restored = AppConfig.from_dict(original.to_dict())
        assert restored.detection.confidence_threshold == 0.9
        assert restored.detection.min_face_size == 50
        assert restored.output.format == "jpg"
        assert restored.output.quality == 75
        assert restored.verbose is True

    def test_save_and_load(self, tmp_path):
        cfg = AppConfig(
            detection=DetectionConfig(confidence_threshold=0.7),
            output=OutputConfig(format="bmp"),
            verbose=True,
        )
        path = tmp_path / "config.json"
        cfg.save(path)

        assert path.exists()
        loaded = AppConfig.load(path)
        assert loaded.detection.confidence_threshold == 0.7
        assert loaded.output.format == "bmp"
        assert loaded.verbose is True

    def test_load_nonexistent_returns_defaults(self, tmp_path):
        path = tmp_path / "nonexistent.json"
        cfg = AppConfig.load(path)
        assert cfg.detection.confidence_threshold == DEFAULT_CONFIDENCE_THRESHOLD
        assert cfg.output.format == DEFAULT_OUTPUT_FORMAT

    def test_save_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "a" / "b" / "c" / "config.json"
        cfg = AppConfig()
        cfg.save(path)
        assert path.exists()

    def test_save_file_is_valid_json(self, tmp_path):
        path = tmp_path / "config.json"
        AppConfig().save(path)
        with open(path) as f:
            data = json.load(f)
        assert "detection" in data


# --- Constants ---


class TestConstants:
    def test_supported_extensions_are_lowercase(self):
        for ext in SUPPORTED_IMAGE_EXTENSIONS:
            assert ext.startswith(".")
            assert ext == ext.lower()

    def test_supported_extensions_has_common_formats(self):
        assert ".jpg" in SUPPORTED_IMAGE_EXTENSIONS
        assert ".png" in SUPPORTED_IMAGE_EXTENSIONS
        assert ".jpeg" in SUPPORTED_IMAGE_EXTENSIONS
