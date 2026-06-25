"""Tests for faceswap.cli module."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from faceswap.cli import (
    args_to_config,
    build_parser,
    main,
    parse_args,
    validate_paths,
)
from faceswap.config import AppConfig


# --- build_parser ---


class TestBuildParser:
    def test_returns_parser(self):
        parser = build_parser()
        assert parser is not None
        assert parser.prog == "faceswap"


# --- parse_args ---


class TestParseArgs:
    def test_required_args(self):
        args = parse_args(["source.png", "target.png"])
        assert args.source == "source.png"
        assert args.target == "target.png"

    def test_missing_args_exits(self):
        with pytest.raises(SystemExit):
            parse_args([])

    def test_output_flag(self):
        args = parse_args(["src.png", "tgt.png", "-o", "/tmp/out.png"])
        assert args.output == "/tmp/out.png"

    def test_confidence_flag(self):
        args = parse_args(["src.png", "tgt.png", "--confidence", "0.8"])
        assert args.confidence == 0.8

    def test_min_face_size_flag(self):
        args = parse_args(["src.png", "tgt.png", "--min-face-size", "40"])
        assert args.min_face_size == 40

    def test_max_faces_flag(self):
        args = parse_args(["src.png", "tgt.png", "--max-faces", "5"])
        assert args.max_faces == 5

    def test_format_flag(self):
        args = parse_args(["src.png", "tgt.png", "--format", "jpg"])
        assert args.format == "jpg"

    def test_invalid_format_exits(self):
        with pytest.raises(SystemExit):
            parse_args(["src.png", "tgt.png", "--format", "gif"])

    def test_quality_flag(self):
        args = parse_args(["src.png", "tgt.png", "--quality", "80"])
        assert args.quality == 80

    def test_verbose_flag(self):
        args = parse_args(["src.png", "tgt.png", "-v"])
        assert args.verbose is True

    def test_dry_run_flag(self):
        args = parse_args(["src.png", "tgt.png", "--dry-run"])
        assert args.dry_run is True

    def test_config_flag(self):
        args = parse_args(["src.png", "tgt.png", "--config", "myconf.json"])
        assert args.config == "myconf.json"

    def test_defaults(self):
        args = parse_args(["src.png", "tgt.png"])
        assert args.output is None
        assert args.confidence == 0.5
        assert args.min_face_size == 20
        assert args.max_faces == 10
        assert args.format == "png"
        assert args.quality == 95
        assert args.verbose is False
        assert args.dry_run is False
        assert args.config is None


# --- args_to_config ---


class TestArgsToConfig:
    def test_basic_conversion(self):
        args = parse_args(["src.png", "tgt.png"])
        cfg = args_to_config(args)
        assert isinstance(cfg, AppConfig)
        assert cfg.detection.confidence_threshold == 0.5
        assert cfg.output.format == "png"

    def test_all_flags(self):
        args = parse_args([
            "src.png",
            "tgt.png",
            "--confidence",
            "0.9",
            "--min-face-size",
            "50",
            "--max-faces",
            "3",
            "--format",
            "jpg",
            "--quality",
            "75",
            "-v",
            "--dry-run",
        ])
        cfg = args_to_config(args)
        assert cfg.detection.confidence_threshold == 0.9
        assert cfg.detection.min_face_size == 50
        assert cfg.detection.max_faces == 3
        assert cfg.output.format == "jpg"
        assert cfg.output.quality == 75
        assert cfg.verbose is True
        assert cfg.dry_run is True

    def test_output_sets_output_dir(self):
        args = parse_args(["src.png", "tgt.png", "-o", "/tmp/outputs/result.png"])
        cfg = args_to_config(args)
        assert cfg.output.output_dir is not None
        assert "/tmp/outputs" in cfg.output.output_dir

    def test_config_file(self, tmp_path):
        import json

        config_data = {
            "detection": {"confidence_threshold": 0.7},
            "output": {"format": "bmp"},
        }
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(config_data))

        args = parse_args(["src.png", "tgt.png", "--config", str(config_file)])
        cfg = args_to_config(args)
        # CLI args override config file
        assert cfg.detection.confidence_threshold == 0.5
        assert cfg.output.format == "png"


# --- validate_paths ---


class TestValidatePaths:
    def test_both_exist(self, tmp_path):
        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()
        args = parse_args([str(src), str(tgt)])
        errors = validate_paths(args)
        assert errors == []

    def test_source_missing(self, tmp_path):
        tgt = tmp_path / "tgt.png"
        tgt.touch()
        args = parse_args(["/nonexistent/src.png", str(tgt)])
        errors = validate_paths(args)
        assert len(errors) == 1
        assert "Source" in errors[0]

    def test_target_missing(self, tmp_path):
        src = tmp_path / "src.png"
        src.touch()
        args = parse_args([str(src), "/nonexistent/tgt.png"])
        errors = validate_paths(args)
        assert len(errors) == 1
        assert "Target" in errors[0]

    def test_both_missing(self):
        args = parse_args(["/no/src.png", "/no/tgt.png"])
        errors = validate_paths(args)
        assert len(errors) == 2


# --- main ---


class TestMain:
    def test_missing_source_returns_1(self):
        code = main(["/nonexistent/src.png", "/nonexistent/tgt.png"])
        assert code == 1

    def test_invalid_config_returns_1(self, tmp_path):
        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()
        code = main([
            str(src),
            str(tgt),
            "--confidence",
            "-1",
            "--dry-run",
        ])
        assert code == 1

    @patch("faceswap.face_swap.FaceSwapper")
    def test_successful_run(self, mock_swapper_cls, tmp_path):
        import numpy as np
        from faceswap.face_swap import SwapResult

        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()

        mock_result = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=1,
            target_faces_count=1,
            swapped_count=1,
            output_path=str(tmp_path / "out.png"),
        )
        mock_instance = MagicMock()
        mock_instance.swap_faces.return_value = mock_result
        mock_swapper_cls.return_value = mock_instance

        code = main([str(src), str(tgt), "--dry-run"])
        assert code == 0

    @patch("faceswap.face_swap.FaceSwapper")
    def test_no_faces_returns_2(self, mock_swapper_cls, tmp_path):
        import numpy as np
        from faceswap.face_swap import SwapResult

        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()

        mock_result = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=0,
            target_faces_count=0,
            swapped_count=0,
        )
        mock_instance = MagicMock()
        mock_instance.swap_faces.return_value = mock_result
        mock_swapper_cls.return_value = mock_instance

        code = main([str(src), str(tgt), "--dry-run"])
        assert code == 2

    @patch("faceswap.face_swap.FaceSwapper")
    def test_exception_returns_1(self, mock_swapper_cls, tmp_path):
        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()

        mock_instance = MagicMock()
        mock_instance.swap_faces.side_effect = RuntimeError("test error")
        mock_swapper_cls.return_value = mock_instance

        code = main([str(src), str(tgt), "--dry-run"])
        assert code == 1

    @patch("faceswap.face_swap.FaceSwapper")
    def test_verbose_output(self, mock_swapper_cls, tmp_path, capsys):
        import numpy as np
        from faceswap.face_swap import SwapResult

        src = tmp_path / "src.png"
        tgt = tmp_path / "tgt.png"
        src.touch()
        tgt.touch()

        mock_result = SwapResult(
            output_image=np.zeros((10, 10, 3), dtype=np.uint8),
            source_faces_count=2,
            target_faces_count=3,
            swapped_count=3,
            output_path="/tmp/out.png",
        )
        mock_instance = MagicMock()
        mock_instance.swap_faces.return_value = mock_result
        mock_swapper_cls.return_value = mock_instance

        code = main([str(src), str(tgt), "-v", "--dry-run"])
        assert code == 0
        captured = capsys.readouterr()
        assert "Source faces detected: 2" in captured.out
        assert "Target faces detected: 3" in captured.out
        assert "Faces swapped: 3" in captured.out
