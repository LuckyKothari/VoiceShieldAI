"""Synthetic Anti-Spoofing Benchmark Generator & Evaluator."""

import io
import time
from collections.abc import Callable

import numpy as np
import soundfile as sf

from packages.evaluation.metrics import EvaluationReport, evaluate_anti_spoofing


class SyntheticAudioGenerator:
    """Generates synthetic audio benchmarks with controlled acoustic anomalies."""

    @staticmethod
    def generate_human_like_speech(
        duration_sec: float = 3.0,
        sample_rate: int = 16000,
        f0: float = 120.0,
    ) -> bytes:
        """Simulate bona-fide human speech with natural pitch jitter, vocal formants, and spectral decay."""
        num_samples = int(duration_sec * sample_rate)
        t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)

        # Micro-jitter in pitch
        jitter = 1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
        phase = np.cumsum(2 * np.pi * f0 * jitter / sample_rate)

        # Harmonic series with natural 1/f^2 spectral decay
        signal = np.zeros(num_samples, dtype=np.float32)
        for harmonic in range(1, 12):
            amplitude = float(1.0 / (harmonic**1.5))
            signal += amplitude * np.sin(harmonic * phase)

        # Natural envelope modulation
        envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 1.5 * t))
        signal = (signal * envelope).astype(np.float32)

        # Normalization
        signal = (signal / (np.max(np.abs(signal)) + 1e-6) * 0.7).astype(np.float32)

        buffer = io.BytesIO()
        sf.write(buffer, signal, sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    @staticmethod
    def generate_synthetic_clone_audio(
        duration_sec: float = 3.0,
        sample_rate: int = 16000,
        f0: float = 120.0,
    ) -> bytes:
        """Simulate AI vocoder synthetic audio with rigid pitch, phase discontinuity, and spectral cutoff."""
        num_samples = int(duration_sec * sample_rate)
        t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)

        # Completely flat robotic pitch (zero natural jitter)
        phase = 2 * np.pi * f0 * t

        # Equal-amplitude artificial harmonics (vocoder buzz)
        signal = np.zeros(num_samples, dtype=np.float32)
        for harmonic in range(1, 8):
            signal += 0.4 * np.sin(harmonic * phase)

        # Add vocoder phase discontinuity / checkerboard artifact
        artifact = 0.15 * np.sin(2 * np.pi * 3800 * t) * np.sign(np.sin(2 * np.pi * 100 * t))
        signal = (signal + artifact).astype(np.float32)

        signal = (signal / (np.max(np.abs(signal)) + 1e-6) * 0.7).astype(np.float32)

        buffer = io.BytesIO()
        sf.write(buffer, signal, sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def run_synthetic_benchmark(
    classifier_fn: Callable[[bytes], float],
    num_samples_per_class: int = 30,
) -> tuple[EvaluationReport, float]:
    """Evaluate a voice classifier against synthetic benchmark datasets."""
    generator = SyntheticAudioGenerator()
    labels: list[int] = []
    scores: list[float] = []
    latencies: list[float] = []

    # Generate Bona-fide (Human) samples -> Label 0
    for i in range(num_samples_per_class):
        f0 = 100.0 + (i % 10) * 15.0
        wav_bytes = generator.generate_human_like_speech(f0=f0)
        t0 = time.perf_counter()
        pred = classifier_fn(wav_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        labels.append(0)
        scores.append(pred)

    # Generate Synthetic Clone samples -> Label 1
    for i in range(num_samples_per_class):
        f0 = 100.0 + (i % 10) * 15.0
        wav_bytes = generator.generate_synthetic_clone_audio(f0=f0)
        t0 = time.perf_counter()
        pred = classifier_fn(wav_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        labels.append(1)
        scores.append(pred)

    labels_arr = np.array(labels, dtype=np.int32)
    scores_arr = np.array(scores, dtype=np.float32)

    report = evaluate_anti_spoofing(labels_arr, scores_arr)
    mean_latency = float(np.mean(latencies))
    return report, mean_latency
