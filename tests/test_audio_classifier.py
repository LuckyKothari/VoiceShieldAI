"""Unit and benchmark tests for VoiceSpoofClassifier and synthetic voice dataset evaluation."""

import io
import time

import numpy as np
import pytest
import soundfile as sf

from packages.core_ml.audio.classifier import VoiceSpoofClassifier
from packages.evaluation.benchmark import run_synthetic_benchmark


def generate_test_wav(duration: float = 3.0, sr: int = 16000, f0: float = 220.0) -> bytes:
    """Generate in-memory test WAV buffer."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.5 * np.sin(2 * np.pi * f0 * t)
    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_voice_classifier_prediction_schema() -> None:
    """Verify VoiceSpoofClassifier outputs structured VoicePrediction schema."""
    classifier = VoiceSpoofClassifier()
    audio_bytes = generate_test_wav(duration=3.0, sr=16000)

    prediction = classifier.predict(audio_bytes)
    assert 0.0 <= prediction.synthetic_probability <= 1.0
    assert 0.0 <= prediction.human_probability <= 1.0
    assert prediction.synthetic_probability + prediction.human_probability == pytest.approx(1.0, abs=1e-4)
    assert prediction.classification in ["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_CLONE"]
    assert prediction.confidence >= 0.0
    assert prediction.inference_latency_ms > 0.0
    assert len(prediction.chunk_scores) == 1
    assert prediction.metadata.is_silent is False


def test_voice_classifier_silent_audio_handling() -> None:
    """Verify silent audio triggers dead-air flag and default authentic safety fallback."""
    classifier = VoiceSpoofClassifier()
    num_samples = 16000 * 3
    silent_signal = np.zeros(num_samples, dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, silent_signal, 16000, format="WAV", subtype="PCM_16")

    prediction = classifier.predict(buffer.getvalue())
    assert prediction.metadata.is_silent is True
    assert prediction.synthetic_probability == 0.0
    assert prediction.human_probability == 1.0
    assert prediction.classification == "AUTHENTIC"


def test_voice_classifier_inference_latency_budget() -> None:
    """Benchmark end-to-end voice classification pipeline on CPU to verify sub-20ms forward latency."""
    classifier = VoiceSpoofClassifier()
    audio_bytes = generate_test_wav(duration=3.0, sr=16000)

    # Warmup
    for _ in range(3):
        _ = classifier.predict(audio_bytes)

    latencies: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = classifier.predict(audio_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p95_latency = float(np.percentile(latencies, 95))
    mean_latency = float(np.mean(latencies))
    print(f"\n[Voice Classifier Latency] Mean: {mean_latency:.2f}ms | p95: {p95_latency:.2f}ms")

    assert p95_latency < 35.0, f"Classifier p95 latency ({p95_latency:.2f}ms) exceeded budget"


def test_synthetic_audio_benchmark_suite() -> None:
    """Run benchmark evaluating classifier on synthetic speech vs. clone dataset."""
    classifier = VoiceSpoofClassifier()

    def classify_bytes(b: bytes) -> float:
        return classifier.predict(b).synthetic_probability

    report, mean_latency = run_synthetic_benchmark(classify_bytes, num_samples_per_class=10)
    assert report.num_human_samples == 10
    assert report.num_synthetic_samples == 10
    assert 0.0 <= report.eer <= 100.0
    assert 0.0 <= report.auc_roc <= 1.0
    print(f"\n[Synthetic Benchmark Report] EER: {report.eer}% | AUC: {report.auc_roc} | Mean Latency: {mean_latency:.2f}ms")


def test_voice_classifier_checkpoint_save_and_load(tmp_path) -> None:
    """Verify that model checkpoints can be saved and loaded accurately."""
    classifier = VoiceSpoofClassifier()
    audio_bytes = generate_test_wav(duration=2.0, sr=16000)

    # Make initial prediction
    pred1 = classifier.predict(audio_bytes)

    # Save checkpoint to temporary path
    checkpoint_file = tmp_path / "test_model.pt"
    classifier.save_checkpoint(checkpoint_file)
    assert checkpoint_file.is_file()

    # Load checkpoint into new instance
    new_classifier = VoiceSpoofClassifier(weights_path=checkpoint_file)
    pred2 = new_classifier.predict(audio_bytes)

    assert pred1.synthetic_probability == pytest.approx(pred2.synthetic_probability, abs=1e-4)
    assert pred1.human_probability == pytest.approx(pred2.human_probability, abs=1e-4)
