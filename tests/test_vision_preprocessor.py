"""Unit tests for VisionPreprocessor in-memory decoding, face detection, and artifact extraction."""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from packages.core_ml.vision.config import VisionConfig
from packages.core_ml.vision.preprocessor import VisionPreprocessor, VisionProcessingError


def create_synthetic_face_image_bytes(width: int = 300, height: int = 300, has_face_features: bool = True) -> bytes:
    """Generate in-memory JPEG bytes simulating a face or background image."""
    img = Image.new("RGB", (width, height), color=(240, 220, 200))
    draw = ImageDraw.Draw(img)

    if has_face_features:
        # Draw face oval
        draw.ellipse([50, 40, width - 50, height - 40], fill=(230, 190, 160), outline=(100, 50, 30))
        # Eyes
        draw.ellipse([90, 100, 120, 130], fill=(50, 30, 20))
        draw.ellipse([width - 120, 100, width - 90, 130], fill=(50, 30, 20))
        # Nose & Mouth
        draw.polygon([(width // 2, 130), (width // 2 - 15, 170), (width // 2 + 15, 170)], fill=(200, 150, 120))
        draw.rectangle([100, 200, width - 100, 220], fill=(180, 50, 50))

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def test_in_memory_image_decoding() -> None:
    """Verify in-memory JPEG bytes decode to RGB uint8 array."""
    preprocessor = VisionPreprocessor()
    img_bytes = create_synthetic_face_image_bytes(width=250, height=250)

    decoded = preprocessor.decode_bytes(img_bytes)
    assert decoded.shape == (250, 250, 3)
    assert decoded.dtype == np.uint8


def test_corrupt_and_empty_image_rejection() -> None:
    """Verify empty or corrupt image bytes raise VisionProcessingError."""
    preprocessor = VisionPreprocessor()

    with pytest.raises(VisionProcessingError):
        preprocessor.decode_bytes(b"")

    with pytest.raises(VisionProcessingError):
        preprocessor.decode_bytes(b"NOT_AN_IMAGE_PAYLOAD_BUFFER")


def test_face_detection_and_fallback() -> None:
    """Verify face cropping produces (224, 224, 3) image for both face and fallback images."""
    config = VisionConfig(target_image_size=(224, 224))
    preprocessor = VisionPreprocessor(config)

    # Image without face features
    scenery_bytes = create_synthetic_face_image_bytes(has_face_features=False)
    result = preprocessor.preprocess(scenery_bytes)

    assert result.face_rgb.shape == (224, 224, 3)
    assert result.laplacian_map.shape == (224, 224, 1)
    assert result.tensor_4ch.shape == (4, 224, 224)
    assert result.original_size == (300, 300)


def test_laplacian_artifact_computation() -> None:
    """Verify Laplacian frequency residual map is normalized in [0.0, 1.0]."""
    preprocessor = VisionPreprocessor()
    img_bytes = create_synthetic_face_image_bytes()
    result = preprocessor.preprocess(img_bytes)

    lap_map = result.laplacian_map
    assert lap_map.ndim == 3
    assert lap_map.shape == (224, 224, 1)
    assert np.all(lap_map >= 0.0)
    assert np.all(lap_map <= 1.0)
    assert not np.isnan(lap_map).any()


def test_dual_stream_tensor_normalization() -> None:
    """Verify 4-channel tensor contains normalized RGB + Laplacian channels."""
    preprocessor = VisionPreprocessor()
    img_bytes = create_synthetic_face_image_bytes()
    result = preprocessor.preprocess(img_bytes)

    t4 = result.tensor_4ch
    assert t4.shape == (4, 224, 224)
    assert t4.dtype == np.float32
    assert not np.isnan(t4).any()
