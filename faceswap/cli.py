"""Command-line interface for FaceSwapPro."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from faceswap.config import AppConfig, DetectionConfig, OutputConfig


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser."""
    parser = argparse.ArgumentParser(
        prog="faceswap",
        description="FaceSwapPro - Swap faces in images using machine learning.",
    )

    parser.add_argument(
        "source",
        help="Path to the source face image.",
    )
    parser.add_argument(
        "target",
        help="Path to the target image.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file path. Defaults to <target_dir>/swapped_<target_name>.<format>.",
    )

    # Detection options
    det_group = parser.add_argument_group("Detection options")
    det_group.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum face detection confidence (0.0-1.0). Default: 0.5.",
    )
    det_group.add_argument(
        "--min-face-size",
        type=int,
        default=20,
        help="Minimum face size in pixels. Default: 20.",
    )
    det_group.add_argument(
        "--max-faces",
        type=int,
        default=10,
        help="Maximum number of faces to detect. Default: 10.",
    )

    # Output options
    out_group = parser.add_argument_group("Output options")
    out_group.add_argument(
        "--format",
        choices=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
        default="png",
        help="Output image format. Default: png.",
    )
    out_group.add_argument(
        "--quality",
        type=int,
        default=95,
        help="Output image quality (1-100). Default: 95.",
    )

    # General options
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON config file.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without saving output files.",
    )

    return parser


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = build_parser()
    return parser.parse_args(argv)


def args_to_config(args: argparse.Namespace) -> AppConfig:
    """Convert parsed CLI arguments to an AppConfig."""
    if args.config:
        config = AppConfig.load(Path(args.config))
    else:
        config = AppConfig()

    config.detection = DetectionConfig(
        confidence_threshold=args.confidence,
        min_face_size=args.min_face_size,
        max_faces=args.max_faces,
    )
    config.output = OutputConfig(
        format=args.format,
        quality=args.quality,
    )
    config.verbose = args.verbose
    config.dry_run = args.dry_run

    if args.output:
        output_dir = str(Path(args.output).parent.resolve())
        config.output.output_dir = output_dir

    return config


def validate_paths(args: argparse.Namespace) -> list[str]:
    """Validate that source and target paths exist. Returns error messages."""
    errors = []
    if not Path(args.source).exists():
        errors.append(f"Source file does not exist: {args.source}")
    if not Path(args.target).exists():
        errors.append(f"Target file does not exist: {args.target}")
    return errors


def main(argv: Optional[list[str]] = None) -> int:
    """Main CLI entry point. Returns exit code."""
    args = parse_args(argv)

    path_errors = validate_paths(args)
    if path_errors:
        for err in path_errors:
            print(f"Error: {err}", file=sys.stderr)
        return 1

    try:
        config = args_to_config(args)
    except (ValueError, OSError) as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1

    config_errors = config.validate()
    if config_errors:
        for err in config_errors:
            print(f"Config error: {err}", file=sys.stderr)
        return 1

    from faceswap.face_swap import FaceSwapper

    try:
        swapper = FaceSwapper(config)
    except RuntimeError as e:
        print(f"Initialization error: {e}", file=sys.stderr)
        return 1

    try:
        result = swapper.swap_faces(
            args.source,
            args.target,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if config.verbose:
        print(f"Source faces detected: {result.source_faces_count}")
        print(f"Target faces detected: {result.target_faces_count}")
        print(f"Faces swapped: {result.swapped_count}")

    if result.output_path:
        print(f"Output saved to: {result.output_path}")

    if not result.success:
        print("Warning: No faces were swapped.", file=sys.stderr)
        return 2

    return 0
