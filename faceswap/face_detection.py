"""Face detection module using OpenCV's DNN or Haar cascades."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from faceswap.config import DetectionConfig


@dataclass
class FaceRect:
    """A detected face bounding box with confidence score."""

    x: int
    y: int
    width: int
    height: int
    confidence: float

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def contains_point(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height

    def iou(self, other: "FaceRect") -> float:
        """Compute Intersection over Union with another FaceRect."""
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection
        if union == 0:
            return 0.0
        return intersection / union


def _apply_nms(
    faces: list[FaceRect], iou_threshold: float = 0.3
) -> list[FaceRect]:
    """Apply non-maximum suppression to remove overlapping detections."""
    if not faces:
        return []

    sorted_faces = sorted(faces, key=lambda f: f.confidence, reverse=True)
    keep = []

    while sorted_faces:
        best = sorted_faces.pop(0)
        keep.append(best)
        sorted_faces = [
            f for f in sorted_faces if best.iou(f) < iou_threshold
        ]

    return keep


def _filter_faces(
    faces: list[FaceRect], config: DetectionConfig
) -> list[FaceRect]:
    """Filter faces by confidence and size, then limit count."""
    filtered = [
        f
        for f in faces
        if f.confidence >= config.confidence_threshold
        and f.width >= config.min_face_size
        and f.height >= config.min_face_size
    ]
    filtered.sort(key=lambda f: f.area, reverse=True)
    return filtered[: config.max_faces]


class HaarFaceDetector:
    """Face detector using OpenCV Haar cascades."""

    CASCADE_FILE = "haarcascade_frontalface_default.xml"

    def __init__(self, config: Optional[DetectionConfig] = None):
        self.config = config or DetectionConfig()
        cascade_path = cv2.data.haarcascades + self.CASCADE_FILE
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    def detect(self, image: np.ndarray) -> list[FaceRect]:
        """Detect faces in an image.

        Args:
            image: BGR image as numpy array.

        Returns:
            List of detected FaceRect objects.

        Raises:
            ValueError: If the image is None, not a numpy array, or has
                an unsupported number of channels.
        """
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("image must be a non-None numpy array")

        if image.ndim == 2:
            gray = image
        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(
                f"image must be a 2D grayscale, 3-channel BGR, or 4-channel BGRA array, "
                f"got shape {image.shape}"
            )
        detections = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.config.min_face_size, self.config.min_face_size),
        )

        faces = []
        if len(detections) > 0:
            for x, y, w, h in detections:
                faces.append(
                    FaceRect(x=int(x), y=int(y), width=int(w), height=int(h), confidence=1.0)
                )

        faces = _apply_nms(faces)
        return _filter_faces(faces, self.config)


def draw_face_boxes(
    image: np.ndarray,
    faces: list[FaceRect],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_confidence: bool = True,
) -> np.ndarray:
    """Draw bounding boxes around detected faces on a copy of the image."""
    output = image.copy()
    for face in faces:
        x, y, w, h = face.to_tuple()
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
        if show_confidence:
            label = f"{face.confidence:.2f}"
            cv2.putText(
                output,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
    return output
