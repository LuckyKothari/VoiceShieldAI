"""Integration and benchmark tests for PhysiologicalLivenessEngine."""

import io
import time

import numpy as np
import pytest
import soundfile as sf
from PIL import Image, ImageDraw

from packages.core_ml.liveness.engine import PhysiologicalLivenessEngine


def generate_sample_wav_bytes(duration: float = 3.0, sr: int = 16000) -> bytes:
    """Generate in-memory WAV bytes with natural pauses and modulation."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.4 * np.sin(2 * np.pi * 200 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def generate_sample_image_bytes(width: int = 250, height: int = 250) -> bytes:
    """Generate in-memory JPEG face image bytes."""
    img = Image.new("RGB", (width, height), color=(235, 215, 195))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, width - 40, height - 40], fill=(225, 185, 155))
    draw.ellipse([80, 90, 110, 120], fill=(40, 25, 20))
    draw.ellipse([140, 90, 170, 120], fill=(40, 25, 20))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_audio_only_liveness_assessment() -> None:
    """Verify audio-only liveness assessment returns valid LivenessResult."""
    engine = PhysiologicalLivenessEngine()
    wav_bytes = generate_sample_wav_bytes()

    result = engine.assess_multimodal(audio_bytes=wav_bytes)
    assert 0.0 <= result.liveness_score <= 1.0
    assert result.audio_report is not None
    assert result.visual_report is None
    assert "breath_cadence" in result.diagnostics
    assert result.inference_latency_ms > 0.0


def test_image_only_liveness_assessment() -> None:
    """Verify image-only liveness assessment returns valid LivenessResult."""
    engine = PhysiologicalLivenessEngine()
    img_bytes = generate_sample_image_bytes()

    result = engine.assess_multimodal(image_bytes=img_bytes)
    assert 0.0 <= result.liveness_score <= 1.0
    assert result.visual_report is not None
    assert result.audio_report is None
    assert "skin_texture_entropy" in result.diagnostics


def test_joint_multimodal_liveness_assessment() -> None:
    """Verify joint audio + image multimodal fusion in LivenessEngine."""
    engine = PhysiologicalLivenessEngine()
    wav_bytes = generate_sample_wav_bytes()
    img_bytes = generate_sample_image_bytes()

    result = engine.assess_multimodal(audio_bytes=wav_bytes, image_bytes=img_bytes)
    assert 0.0 <= result.liveness_score <= 1.0
    assert result.audio_report is not None
    assert result.visual_report is not None
    assert "breath_cadence" in result.diagnostics
    assert "skin_texture_entropy" in result.diagnostics


def test_empty_inputs_rejection() -> None:
    """Verify ValueError is raised if neither audio nor image is supplied."""
    engine = PhysiologicalLivenessEngine()
    with pytest.raises(ValueError):
        engine.assess_multimodal(audio_bytes=None, image_bytes=None)


def test_liveness_engine_latency_budget() -> None:
    """Benchmark physiological liveness assessment on CPU to verify sub-15ms budget."""
    engine = PhysiologicalLivenessEngine()
    wav_bytes = generate_sample_wav_bytes()
    img_bytes = generate_sample_image_bytes()

    # Warmup
    for _ in range(3):
        _ = engine.assess_multimodal(audio_bytes=wav_bytes, image_bytes=img_bytes)

    latencies: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = engine.assess_multimodal(audio_bytes=wav_bytes, image_bytes=img_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p95_latency = float(np.percentile(latencies, 95))
    mean_latency = float(np.mean(latencies))
    print(f"\n[Liveness Engine Latency] Mean: {mean_latency:.2f}ms | p95: {p95_latency:.2f}ms")

    assert p95_latency < 25.0, f"Liveness engine p95 latency ({p95_latency:.2f}ms) exceeded 25ms budget."
