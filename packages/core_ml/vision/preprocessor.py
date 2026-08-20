"""In-Memory Vision Preprocessor for Face Extraction and High-Pass Artifact Analysis."""

import io
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
from PIL import Image

from packages.core_ml.vision.config import VisionConfig


class VisionProcessingError(Exception):
    """Raised when image decoding, face detection, or visual tensor transformation fails."""


@dataclass
class FaceCropResult:
    """Encapsulates cropped face array, bounding box, and detection status."""

    face_rgb: np.ndarray  # Shape: (224, 224, 3), dtype: uint8 [0, 255]
    laplacian_map: np.ndarray  # Shape: (224, 224, 1), dtype: float32 [0.0, 1.0]
    tensor_4ch: np.ndarray  # Shape: (4, 224, 224), dtype: float32 normalized
    face_detected: bool
    bounding_box: tuple[int, int, int, int] | None  # (x, y, w, h)
    original_size: tuple[int, int]  # (H, W)


class VisionPreprocessor:
    """Performs in-memory decoding, face alignment, and dual-domain artifact tensor extraction."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig()
        self.face_cascade: Any = None
        if hasattr(cv2, "CascadeClassifier"):
            cascade_data: Any = getattr(cv2, "data", None)
            cascade_dir = str(cascade_data.haarcascades) if cascade_data and hasattr(cascade_data, "haarcascades") else ""
            cascade_path = cascade_dir + "haarcascade_frontalface_default.xml"
            try:
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
            except Exception:
                self.face_cascade = None

    def decode_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes into RGB NumPy array in-memory.

        Returns:
            RGB uint8 array of shape (H, W, 3).
        """
        if not image_bytes or len(image_bytes) < 16:
            raise VisionProcessingError("Image payload is empty or too short.")

        try:
            # First try cv2.imdecode
            nparr = np.frombuffer(image_bytes, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                return cast(np.ndarray, img_rgb)
        except Exception:
            pass

        # Fallback to PIL in-memory decode
        try:
            buffer = io.BytesIO(image_bytes)
            with Image.open(buffer) as pil_img:
                rgb_pil = pil_img.convert("RGB")
                return np.array(rgb_pil)
        except Exception as e:
            raise VisionProcessingError(f"Failed to decode in-memory image buffer: {e}") from e

    def detect_and_crop_face(self, image_rgb: np.ndarray) -> tuple[np.ndarray, bool, tuple[int, int, int, int] | None]:
        """Detect dominant face with margin expansion, falling back to central square crop."""
        h, w, _ = image_rgb.shape
        target_h, target_w = self.config.target_image_size
        detected_bbox: tuple[int, int, int, int] | None = None

        # Strategy 1: Haar Cascade (if available)
        if self.face_cascade is not None:
            try:
                gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=self.config.face_detection_scale_factor,
                    minNeighbors=self.config.face_detection_min_neighbors,
                    minSize=self.config.min_face_size,
                )
                if len(faces) > 0:
                    largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
                    fx, fy, fw, fh = largest_face
                    detected_bbox = (int(fx), int(fy), int(fw), int(fh))
            except Exception:
                detected_bbox = None

        # Strategy 2: Fast Skin-Tone & Facial Contour Localizer (zero-dependency fallback)
        if detected_bbox is None:
            try:
                ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
                # Standard human skin chromatic bounds
                skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
                contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid_boxes: list[tuple[int, int, int, int]] = []
                for c in contours:
                    area = cv2.contourArea(c)
                    if area >= (self.config.min_face_size[0] * self.config.min_face_size[1]):
                        bx, by, bw, bh = cv2.boundingRect(c)
                        aspect_ratio = float(bh) / max(float(bw), 1.0)
                        # Typical facial aspect ratio
                        if 0.65 <= aspect_ratio <= 1.8:
                            valid_boxes.append((int(bx), int(by), int(bw), int(bh)))
                if valid_boxes:
                    largest = max(valid_boxes, key=lambda r: r[2] * r[3])
                    detected_bbox = largest
            except Exception:
                detected_bbox = None

        # If a face bounding box was found (via Strategy 1 or 2)
        if detected_bbox is not None:
            fx, fy, fw, fh = detected_bbox
            margin_x = int(fw * self.config.face_margin_ratio)
            margin_y = int(fh * self.config.face_margin_ratio)

            x1 = max(0, fx - margin_x)
            y1 = max(0, fy - margin_y)
            x2 = min(w, fx + fw + margin_x)
            y2 = min(h, fy + fh + margin_y)

            face_crop = image_rgb[y1:y2, x1:x2]
            interpolation = cv2.INTER_AREA if (x2 - x1) > target_w else cv2.INTER_CUBIC
            resized_face = cv2.resize(face_crop, (target_w, target_h), interpolation=interpolation)
            return cast(np.ndarray, resized_face), True, detected_bbox

        # Strategy 3: Central square crop fallback
        crop_size = min(h, w)
        start_y = (h - crop_size) // 2
        start_x = (w - crop_size) // 2
        center_crop = image_rgb[start_y : start_y + crop_size, start_x : start_x + crop_size]
        interpolation = cv2.INTER_AREA if crop_size > target_w else cv2.INTER_CUBIC
        resized_fallback = cv2.resize(center_crop, (target_w, target_h), interpolation=interpolation)
        return cast(np.ndarray, resized_fallback), False, None

    def compute_laplacian_artifact_map(self, face_rgb: np.ndarray) -> np.ndarray:
        """Compute high-pass Laplacian spatial gradient residual map.

        Returns:
            Array of shape (224, 224, 1) normalized in [0.0, 1.0].
        """
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        abs_laplacian = np.abs(laplacian)
        max_val = np.max(abs_laplacian)
        if max_val > 1e-6:
            norm_laplacian = abs_laplacian / max_val
        else:
            norm_laplacian = abs_laplacian
        res: np.ndarray = norm_laplacian[..., np.newaxis].astype(np.float32)
        return res

    def normalize_tensor_4ch(self, face_rgb: np.ndarray, laplacian_map: np.ndarray) -> np.ndarray:
        """Standardize RGB channels with ImageNet stats and concatenate Laplacian channel."""
        rgb_float = face_rgb.astype(np.float32) / 255.0

        # Channel-wise normalization
        mean = np.array(self.config.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.config.std, dtype=np.float32).reshape(1, 1, 3)
        norm_rgb = (rgb_float - mean) / std

        # Transpose to (3, H, W) and (1, H, W)
        norm_rgb_ch = np.transpose(norm_rgb, (2, 0, 1))
        lap_ch = np.transpose(laplacian_map, (2, 0, 1))

        # Combine into 4-channel tensor (4, 224, 224)
        _, h, w = norm_rgb_ch.shape
        tensor_4ch = np.empty((4, h, w), dtype=np.float32)
        tensor_4ch[:3] = norm_rgb_ch
        tensor_4ch[3:] = lap_ch
        out_tensor: np.ndarray = tensor_4ch
        return out_tensor

    def preprocess(self, image_bytes: bytes) -> FaceCropResult:
        """Complete in-memory vision preprocessing pipeline.

        Returns:
            FaceCropResult containing normalized RGB crop, Laplacian map, and 4-channel tensor.
        """
        image_rgb = self.decode_bytes(image_bytes)
        orig_h, orig_w, _ = image_rgb.shape

        face_rgb, face_detected, bbox = self.detect_and_crop_face(image_rgb)
        laplacian_map = self.compute_laplacian_artifact_map(face_rgb)
        tensor_4ch = self.normalize_tensor_4ch(face_rgb, laplacian_map)

        return FaceCropResult(
            face_rgb=face_rgb,
            laplacian_map=laplacian_map,
            tensor_4ch=tensor_4ch,
            face_detected=face_detected,
            bounding_box=bbox,
            original_size=(orig_h, orig_w),
        )
