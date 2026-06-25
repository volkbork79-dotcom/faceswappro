"""Configuration management for FaceSwapPro."""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_CONFIG_PATH = Path.home() / ".faceswappro" / "config.json"

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"})

MIN_FACE_SIZE = 20
MAX_FACE_SIZE = 4096
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_OUTPUT_FORMAT = "png"
DEFAULT_OUTPUT_QUALITY = 95


@dataclass
class DetectionConfig:
    """Configuration for face detection."""

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    min_face_size: int = MIN_FACE_SIZE
    max_faces: int = 10

    def validate(self) -> list[str]:
        """Validate detection config values. Returns list of error messages."""
        errors = []
        if not 0.0 <= self.confidence_threshold <= 1.0:
            errors.append(
                f"confidence_threshold must be between 0.0 and 1.0, got {self.confidence_threshold}"
            )
        if self.min_face_size < MIN_FACE_SIZE:
            errors.append(
                f"min_face_size must be >= {MIN_FACE_SIZE}, got {self.min_face_size}"
            )
        if self.min_face_size > MAX_FACE_SIZE:
            errors.append(
                f"min_face_size must be <= {MAX_FACE_SIZE}, got {self.min_face_size}"
            )
        if self.max_faces < 1:
            errors.append(f"max_faces must be >= 1, got {self.max_faces}")
        return errors


@dataclass
class OutputConfig:
    """Configuration for output settings."""

    format: str = DEFAULT_OUTPUT_FORMAT
    quality: int = DEFAULT_OUTPUT_QUALITY
    output_dir: Optional[str] = None
    prefix: str = "swapped_"

    def validate(self) -> list[str]:
        """Validate output config values. Returns list of error messages."""
        errors = []
        valid_formats = {"png", "jpg", "jpeg", "bmp", "tiff", "webp"}
        if self.format not in valid_formats:
            errors.append(f"format must be one of {valid_formats}, got '{self.format}'")
        if not 1 <= self.quality <= 100:
            errors.append(f"quality must be between 1 and 100, got {self.quality}")
        if self.output_dir is not None and not os.path.isabs(self.output_dir):
            errors.append(f"output_dir must be an absolute path, got '{self.output_dir}'")
        return errors

    def get_output_path(self, source_path: str) -> str:
        """Generate output file path from a source image path."""
        source = Path(source_path)
        stem = source.stem
        out_name = f"{self.prefix}{stem}.{self.format}"
        if self.output_dir:
            return str(Path(self.output_dir) / out_name)
        return str(source.parent / out_name)


@dataclass
class AppConfig:
    """Top-level application configuration."""

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    verbose: bool = False
    dry_run: bool = False

    def validate(self) -> list[str]:
        """Validate the full configuration. Returns list of error messages."""
        errors = []
        errors.extend(self.detection.validate())
        errors.extend(self.output.validate())
        return errors

    def to_dict(self) -> dict:
        """Serialize config to a dictionary."""
        return asdict(self)

    def save(self, path: Optional[Path] = None) -> None:
        """Save configuration to a JSON file.

        Raises:
            OSError: If the file cannot be written (permission denied, disk full, etc.).
        """
        path = path or DEFAULT_CONFIG_PATH
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise OSError(
                f"Cannot create config directory {path.parent}: {e}"
            ) from e
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
        except OSError as e:
            raise OSError(
                f"Cannot write config file {path}: {e}"
            ) from e

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        """Create an AppConfig from a dictionary.

        Raises:
            ValueError: If the dictionary contains invalid or unexpected keys.
        """
        detection_data = data.get("detection", {})
        output_data = data.get("output", {})

        valid_detection_keys = {"confidence_threshold", "min_face_size", "max_faces"}
        invalid_det = set(detection_data) - valid_detection_keys
        if invalid_det:
            raise ValueError(
                f"Unknown detection config keys: {sorted(invalid_det)}. "
                f"Valid keys: {sorted(valid_detection_keys)}"
            )

        valid_output_keys = {"format", "quality", "output_dir", "prefix"}
        invalid_out = set(output_data) - valid_output_keys
        if invalid_out:
            raise ValueError(
                f"Unknown output config keys: {sorted(invalid_out)}. "
                f"Valid keys: {sorted(valid_output_keys)}"
            )

        valid_top_keys = {"detection", "output", "verbose", "dry_run"}
        invalid_top = set(data) - valid_top_keys
        if invalid_top:
            raise ValueError(
                f"Unknown config keys: {sorted(invalid_top)}. "
                f"Valid keys: {sorted(valid_top_keys)}"
            )

        return cls(
            detection=DetectionConfig(**detection_data),
            output=OutputConfig(**output_data),
            verbose=data.get("verbose", False),
            dry_run=data.get("dry_run", False),
        )

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        """Load configuration from a JSON file. Returns defaults if file not found.

        Raises:
            ValueError: If the config file contains invalid JSON or unknown keys.
            OSError: If the file exists but cannot be read.
        """
        path = path or DEFAULT_CONFIG_PATH
        if not path.exists():
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in config file {path}: {e}"
            ) from e
        except OSError as e:
            raise OSError(
                f"Cannot read config file {path}: {e}"
            ) from e
        return cls.from_dict(data)
