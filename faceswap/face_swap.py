"""Core face swapping logic."""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from faceswap.config import AppConfig
from faceswap.face_detection import FaceRect, HaarFaceDetector
from faceswap.image_utils import load_image, save_image

logger = logging.getLogger(__name__)


@dataclass
class SwapResult:
    """Result of a face swap operation."""

    output_image: np.ndarray
    source_faces_count: int
    target_faces_count: int
    swapped_count: int
    output_path: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.swapped_count > 0


def create_face_mask(
    shape: tuple[int, int], face: FaceRect, feather: int = 15
) -> np.ndarray:
    """Create an elliptical mask for blending a face region.

    Args:
        shape: (height, width) of the output mask.
        face: Face bounding box.
        feather: Gaussian blur kernel size for feathering edges.

    Returns:
        Float32 mask array with values 0.0-1.0.
    """
    mask = np.zeros(shape[:2], dtype=np.float32)
    center = face.center
    axes = (face.width // 2, face.height // 2)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

    if feather > 0:
        ksize = feather | 1  # ensure odd
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)

    return mask


def align_face_region(
    source_face_img: np.ndarray,
    source_rect: FaceRect,
    target_rect: FaceRect,
) -> np.ndarray:
    """Resize and align a source face region to match a target face region.

    Returns:
        Resized source face image matching the target face dimensions.
    """
    return cv2.resize(
        source_face_img,
        (target_rect.width, target_rect.height),
        interpolation=cv2.INTER_LINEAR,
    )


def blend_faces(
    target_image: np.ndarray,
    source_face_img: np.ndarray,
    target_rect: FaceRect,
    mask: np.ndarray,
) -> np.ndarray:
    """Blend a source face onto a target image using a mask.

    Args:
        target_image: Full target image.
        source_face_img: Resized source face (must match target_rect dimensions).
        target_rect: Where to place the face on the target.
        mask: Float32 mask array for the face region.

    Returns:
        New image with the face blended in.
    """
    result = target_image.copy()
    x, y, w, h = target_rect.to_tuple()

    # Clamp to image bounds
    img_h, img_w = result.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)

    # Compute offsets into the source face
    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    if x2 <= x1 or y2 <= y1:
        return result

    face_region = source_face_img[sy1:sy2, sx1:sx2]
    mask_region = mask[sy1:sy2, sx1:sx2]

    if mask_region.ndim == 2:
        mask_region = mask_region[:, :, np.newaxis]

    target_region = result[y1:y2, x1:x2].astype(np.float32)
    face_region_f = face_region.astype(np.float32)

    blended = face_region_f * mask_region + target_region * (1.0 - mask_region)
    result[y1:y2, x1:x2] = blended.astype(np.uint8)

    return result


def color_correct(
    source_face: np.ndarray,
    target_region: np.ndarray,
) -> np.ndarray:
    """Apply simple color correction to match the source face to the target.

    Uses mean/std transfer in LAB color space.

    Raises:
        ValueError: If images are not 3-channel BGR.
    """
    if source_face.size == 0 or target_region.size == 0:
        return source_face

    if source_face.ndim != 3 or source_face.shape[2] != 3:
        raise ValueError(
            f"source_face must be a 3-channel BGR image, "
            f"got shape {source_face.shape}"
        )
    if target_region.ndim != 3 or target_region.shape[2] != 3:
        raise ValueError(
            f"target_region must be a 3-channel BGR image, "
            f"got shape {target_region.shape}"
        )

    src_lab = cv2.cvtColor(source_face, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_region, cv2.COLOR_BGR2LAB).astype(np.float32)

    for i in range(3):
        src_mean, src_std = src_lab[:, :, i].mean(), src_lab[:, :, i].std()
        tgt_mean, tgt_std = tgt_lab[:, :, i].mean(), tgt_lab[:, :, i].std()

        if src_std < 1e-6:
            continue

        src_lab[:, :, i] = (src_lab[:, :, i] - src_mean) * (tgt_std / src_std) + tgt_mean

    src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)


class FaceSwapper:
    """High-level face swapping pipeline."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self._detector = HaarFaceDetector(self.config.detection)

    def swap_faces(
        self,
        source_path: str,
        target_path: str,
        output_path: Optional[str] = None,
    ) -> SwapResult:
        """Swap the first detected face from source onto all faces in target.

        Args:
            source_path: Path to the source face image.
            target_path: Path to the target image.
            output_path: Optional output path. If None, uses config.

        Returns:
            SwapResult with the output image and metadata.
        """
        source_img = load_image(source_path)
        target_img = load_image(target_path)

        source_faces = self._detector.detect(source_img)
        target_faces = self._detector.detect(target_img)

        if not source_faces:
            logger.warning("No faces detected in source image: %s", source_path)
            return SwapResult(
                output_image=target_img,
                source_faces_count=0,
                target_faces_count=len(target_faces),
                swapped_count=0,
            )

        if not target_faces:
            logger.warning("No faces detected in target image: %s", target_path)
            return SwapResult(
                output_image=target_img,
                source_faces_count=len(source_faces),
                target_faces_count=0,
                swapped_count=0,
            )

        source_face = source_faces[0]
        sx, sy, sw, sh = source_face.to_tuple()
        source_face_img = source_img[sy : sy + sh, sx : sx + sw]

        result = target_img.copy()
        swapped = 0

        for target_face in target_faces:
            tx, ty, tw, th = target_face.to_tuple()
            target_region = target_img[ty : ty + th, tx : tx + tw]

            aligned = align_face_region(source_face_img, source_face, target_face)
            corrected = color_correct(aligned, target_region)

            mask = create_face_mask((th, tw), FaceRect(0, 0, tw, th, 1.0))
            result = blend_faces(result, corrected, target_face, mask)
            swapped += 1

        out_path = None
        if not self.config.dry_run:
            if output_path is None:
                output_path = self.config.output.get_output_path(target_path)
            try:
                save_image(result, output_path, self.config.output.quality)
            except (OSError, ValueError) as e:
                raise OSError(
                    f"Face swap succeeded but failed to save output to "
                    f"{output_path}: {e}"
                ) from e
            out_path = output_path

        return SwapResult(
            output_image=result,
            source_faces_count=len(source_faces),
            target_faces_count=len(target_faces),
            swapped_count=swapped,
            output_path=out_path,
        )
