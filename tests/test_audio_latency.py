"""Benchmark tests measuring audio preprocessing and feature extraction latency."""

import io
import time

import numpy as np
import soundfile as sf

from packages.core_ml.audio.config import AudioConfig
from packages.core_ml.audio.features import SpectrogramExtractor
from packages.core_ml.audio.preprocessor import AudioPreprocessor


def generate_benchmark_audio(duration: float = 3.0, sr: int = 44100) -> bytes:
    """Generate 44.1kHz audio requiring decoding, resampling to 16kHz, and feature extraction."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.random.randn(num_samples).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_audio_pipeline_p95_latency_budget() -> None:
    """Benchmark full audio ingestion pipeline to verify p95 latency < 30ms on CPU."""
    config = AudioConfig()
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    audio_bytes = generate_benchmark_audio(duration=3.0, sr=44100)

    # Warmup
    for _ in range(5):
        chunks, meta = preprocessor.preprocess(audio_bytes)
        _ = extractor.extract_features(chunks, meta)

    latencies_ms: list[float] = []
    num_iterations = 50

    for _ in range(num_iterations):
        t0 = time.perf_counter()
        chunks, meta = preprocessor.preprocess(audio_bytes)
        _ = extractor.extract_features(chunks, meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

    p95_latency = np.percentile(latencies_ms, 95)
    mean_latency = np.mean(latencies_ms)
    min_latency = np.min(latencies_ms)

    print(
        f"\n[Audio Latency Benchmark] Mean: {mean_latency:.2f}ms | Min: {min_latency:.2f}ms | p95: {p95_latency:.2f}ms"
    )

    # Validate against strict sub-30ms performance budget
    assert p95_latency < 30.0, f"p95 latency ({p95_latency:.2f}ms) exceeded 30ms budget"
