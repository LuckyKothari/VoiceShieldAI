"""Integration and benchmark tests for MultiModalFusionEngine."""

import io
import time

import numpy as np
import pytest
import soundfile as sf
from PIL import Image, ImageDraw

from packages.core_ml.fusion.engine import MultiModalFusionEngine


def generate_test_audio_bytes(duration: float = 3.0, sr: int = 16000) -> bytes:
    """Generate in-memory WAV audio bytes."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.5 * np.sin(2 * np.pi * 220 * t)
    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def generate_test_image_bytes(width: int = 250, height: int = 250) -> bytes:
    """Generate in-memory portrait JPEG image bytes."""
    img = Image.new("RGB", (width, height), color=(240, 220, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, width - 40, height - 40], fill=(230, 190, 160))
    draw.ellipse([80, 90, 110, 120], fill=(40, 25, 20))
    draw.ellipse([140, 90, 170, 120], fill=(40, 25, 20))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_multimodal_fusion_engine_joint_analysis() -> None:
    """Verify MultiModalFusionEngine returns complete TrustScoreResult for joint streams."""
    engine = MultiModalFusionEngine()
    audio_bytes = generate_test_audio_bytes()
    image_bytes = generate_test_image_bytes()

    result = engine.analyze(audio_bytes=audio_bytes, image_bytes=image_bytes)

    assert 0.0 <= result.human_trust_score <= 100.0
    assert 0.0 <= result.synthetic_threat_score <= 100.0
    assert result.human_trust_score + result.synthetic_threat_score == pytest.approx(100.0, abs=1e-2)
    assert result.threat_level in ["VERIFIED_HUMAN", "SUSPICIOUS_LOW_CONFIDENCE", "AI_GENERATED_THREAT", "HIGH_RISK_SPOOF"]
    assert result.voice_prediction is not None
    assert result.image_prediction is not None
    assert result.liveness_result is not None
    assert "voice" in result.modality_weights
    assert "image" in result.modality_weights
    assert "liveness" in result.modality_weights
    assert result.fusion_latency_ms > 0.0


def test_multimodal_fusion_engine_audio_only() -> None:
    """Verify audio-only input works and normalizes cleanly."""
    engine = MultiModalFusionEngine()
    audio_bytes = generate_test_audio_bytes()

    result = engine.analyze(audio_bytes=audio_bytes)
    assert result.voice_prediction is not None
    assert result.image_prediction is None
    assert result.liveness_result is not None
    assert "voice" in result.modality_weights
    assert "image" not in result.modality_weights


def test_multimodal_fusion_engine_image_only() -> None:
    """Verify image-only input works and normalizes cleanly."""
    engine = MultiModalFusionEngine()
    image_bytes = generate_test_image_bytes()

    result = engine.analyze(image_bytes=image_bytes)
    assert result.voice_prediction is None
    assert result.image_prediction is not None
    assert result.liveness_result is not None
    assert "image" in result.modality_weights
    assert "voice" not in result.modality_weights


def test_multimodal_fusion_latency_budget() -> None:
    """Benchmark full multimodal engine (Audio + Image + Liveness + Fusion) verifying latency budget < 45ms."""
    engine = MultiModalFusionEngine()
    audio_bytes = generate_test_audio_bytes()
    image_bytes = generate_test_image_bytes()

    # Warmup
    for _ in range(3):
        _ = engine.analyze(audio_bytes=audio_bytes, image_bytes=image_bytes)

    latencies: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = engine.analyze(audio_bytes=audio_bytes, image_bytes=image_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p95_latency = float(np.percentile(latencies, 95))
    mean_latency = float(np.mean(latencies))
    print(f"\n[MultiModal Fusion Latency] Mean: {mean_latency:.2f}ms | p95: {p95_latency:.2f}ms")

    assert p95_latency < 45.0, f"Multimodal pipeline p95 latency ({p95_latency:.2f}ms) exceeded 45ms budget."
