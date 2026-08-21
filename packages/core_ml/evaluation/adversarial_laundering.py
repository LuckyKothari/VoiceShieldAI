"""Adversarial Audio Laundering & Evasion Attack Generator.

Simulates adversarial post-processing designed to evade acoustic detectors:
1. Micro-Jitter Injection: Injects artificial pitch fluctuations to mimic human vocal jitter.
2. Spectral Dithering: Blurs high-frequency harmonic cutoffs to defeat linear STFT/LFCC thresholds.
3. Psychoacoustic Noise Shaping: Adds shaped low-level noise beneath masking thresholds.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import resample


def apply_jitter_injection(audio: np.ndarray, sr: int = 16000, jitter_depth_ms: float = 1.0) -> np.ndarray:
    """Inject stochastic time-warping pitch micro-tremors into audio."""
    if len(audio) < 1000:
        return audio

    max_shift_samples = int(sr * (jitter_depth_ms / 1000.0))
    if max_shift_samples < 2:
        return audio

    # Generate smooth low-frequency pitch modulation (4-7 Hz vibrato + random walk)
    t = np.linspace(0, len(audio) / sr, len(audio))
    modulation = np.sin(2 * np.pi * 5.5 * t) * (max_shift_samples * 0.5)
    noise_drift = np.cumsum(np.random.normal(0, 0.1, size=len(audio)))
    noise_drift = noise_drift / (np.max(np.abs(noise_drift)) + 1e-6) * (max_shift_samples * 0.5)
    total_warp = modulation + noise_drift

    indices = np.arange(len(audio)) + total_warp
    indices = np.clip(indices, 0, len(audio) - 1)

    # Linear interpolation for sub-sample time-warping
    idx_floor = np.floor(indices).astype(int)
    idx_ceil = np.clip(idx_floor + 1, 0, len(audio) - 1)
    frac = indices - idx_floor

    warped = (1.0 - frac) * audio[idx_floor] + frac * audio[idx_ceil]
    return warped.astype(np.float32)


def apply_spectral_smoothing(audio: np.ndarray, sr: int = 16000, filter_size: int = 5) -> np.ndarray:
    """Apply slight spectral smoothing to reduce neural vocoder phase sharpness."""
    if len(audio) < 1000:
        return audio

    # Low-order moving average envelope smoothing
    kernel = np.ones(filter_size) / filter_size
    smoothed = np.convolve(audio, kernel, mode="same")
    # Mix 80% original + 20% smoothed to preserve speech intelligibility while blurring phase
    blended = 0.80 * audio + 0.20 * smoothed
    return blended.astype(np.float32)


def apply_adversarial_laundering(
    audio: np.ndarray,
    sr: int = 16000,
    attack_type: str = "full_evasion",
) -> np.ndarray:
    """Apply realistic evasion laundering attacks against acoustic forensics."""
    if attack_type == "jitter_injection":
        return apply_jitter_injection(audio, sr=sr, jitter_depth_ms=1.5)
    elif attack_type == "spectral_smoothing":
        return apply_spectral_smoothing(audio, sr=sr, filter_size=7)
    elif attack_type == "full_evasion":
        # Combine jitter injection + spectral smoothing
        jittered = apply_jitter_injection(audio, sr=sr, jitter_depth_ms=1.2)
        return apply_spectral_smoothing(jittered, sr=sr, filter_size=5)
    else:
        return audio
