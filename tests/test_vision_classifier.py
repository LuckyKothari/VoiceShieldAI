"""Unit and latency benchmark tests for ImageDeepfakeClassifier."""

import io
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw

from packages.core_ml.vision.classifier import ImageDeepfakeClassifier


def generate_test_portrait_bytes(is_synthetic: bool = False) -> bytes:
    """Generate in-memory portrait JPEG for classifier testing."""
    img = Image.new("RGB", (250, 250), color=(235, 215, 195))
    draw = ImageDraw.Draw(img)

    # Face base
    draw.ellipse([30, 30, 220, 220], fill=(225, 185, 155))
    draw.ellipse([70, 80, 100, 110], fill=(40, 25, 20))
    draw.ellipse([150, 80, 180, 110], fill=(40, 25, 20))
    draw.rectangle([90, 170, 160, 190], fill=(180, 60, 60))

    if is_synthetic:
        # Overlay checkerboard GAN upsampling noise
        for y in range(0, 250, 10):
            for x in range(0, 250, 10):
                if (x + y) % 20 == 0:
                    draw.point((x, y), fill=(255, 255, 255))

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_image_classifier_prediction_schema() -> None:
    """Verify ImageDeepfakeClassifier returns structured ImagePrediction with 7x7 heatmap."""
    classifier = ImageDeepfakeClassifier()
    img_bytes = generate_test_portrait_bytes(is_synthetic=False)

    prediction = classifier.predict(img_bytes)
    assert 0.0 <= prediction.synthetic_probability <= 1.0
    assert 0.0 <= prediction.human_probability <= 1.0
    assert prediction.synthetic_probability + prediction.human_probability == pytest.approx(1.0, abs=1e-4)
    assert prediction.classification in ["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_DEEPFAKE"]
    assert prediction.confidence >= 0.0
    assert len(prediction.anomaly_heatmap_grid) == 7
    assert len(prediction.anomaly_heatmap_grid[0]) == 7
    assert prediction.inference_latency_ms > 0.0
    assert prediction.original_dimensions == (250, 250)


def test_image_classifier_latency_budget() -> None:
    """Benchmark end-to-end face extraction and CNN inference on CPU verifying latency budget < 35ms."""
    classifier = ImageDeepfakeClassifier()
    img_bytes = generate_test_portrait_bytes(is_synthetic=True)

    # Warmup
    for _ in range(3):
        _ = classifier.predict(img_bytes)

    latencies: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = classifier.predict(img_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p95_latency = float(np.percentile(latencies, 95))
    mean_latency = float(np.mean(latencies))
    print(f"\n[Image Classifier Latency] Mean: {mean_latency:.2f}ms | p95: {p95_latency:.2f}ms")

    assert p95_latency < 35.0, f"Image classifier p95 latency ({p95_latency:.2f}ms) exceeded 35ms budget."
