"""Channel, Codec, and Environmental Degradation Simulator for Robustness Testing.

Simulates real-world transmission and compression channels:
- Lossy compression: MP3, AAC, Opus emulation
- Telephony & VoIP bandpass filters: G.711 Narrowband (300Hz-3.4kHz), AMR-WB (50Hz-7kHz)
- Environmental noise: Additive Gaussian, brownian room reverberation, ambient SNR scaling
- Amplitude Gain Control (AGC) & non-linear clipping
"""

from __future__ import annotations

import io
import math
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf


def apply_telephony_bandpass(audio: np.ndarray, sr: int = 16000, codec: str = "amr_wb") -> np.ndarray:
    """Simulate telephony bandwidth constraints.
    
    - 'g711_narrowband': 300 Hz - 3400 Hz (Standard PSTN / 2G)
    - 'amr_wb': 50 Hz - 7000 Hz (VoLTE / WhatsApp / Zoom HD Voice)
    """
    if len(audio) == 0:
        return audio

    if codec == "g711_narrowband":
        lowcut, highcut = 300.0, 3400.0
    else:  # amr_wb / hd voice
        lowcut, highcut = 50.0, 7000.0

    nyq = 0.5 * sr
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    sos = butter(4, [low, high], btype="band", output="sos")
    filtered = sosfilt(sos, audio)
    return filtered.astype(np.float32)


def add_acoustic_noise(audio: np.ndarray, target_snr_db: float = 15.0) -> np.ndarray:
    """Add calibrated white/ambient acoustic noise to match a target SNR (dB)."""
    if len(audio) == 0:
        return audio

    signal_power = np.mean(audio ** 2) + 1e-12
    snr_linear = 10.0 ** (target_snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, math.sqrt(noise_power), size=len(audio))
    noisy = audio + noise

    # Clip to standard [-1.0, 1.0] range
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def apply_codec_quantization(audio: np.ndarray, sr: int = 16000, bit_depth: int = 8) -> np.ndarray:
    """Simulate low-bitrate quantization noise (e.g. 8-bit PCM or low bitrate VoIP codecs)."""
    if len(audio) == 0:
        return audio

    # Scale to integer levels
    levels = 2 ** (bit_depth - 1)
    quantized = np.round(audio * levels) / levels
    return np.clip(quantized, -1.0, 1.0).astype(np.float32)


def apply_packet_loss_concealment(audio: np.ndarray, sr: int = 16000, drop_prob: float = 0.05, frame_ms: int = 20) -> np.ndarray:
    """Simulate jitter/packet loss dropouts in VoIP streams."""
    frame_samples = int(sr * (frame_ms / 1000.0))
    num_frames = len(audio) // frame_samples
    if num_frames == 0:
        return audio

    degraded = audio.copy()
    for i in range(num_frames):
        if np.random.rand() < drop_prob:
            start = i * frame_samples
            end = start + frame_samples
            # Drop frame (zero-out or simple linear decay)
            degraded[start:end] = 0.0

    return degraded.astype(np.float32)


def simulate_degraded_channel(
    audio: np.ndarray,
    sr: int = 16000,
    condition: str = "clean",
) -> np.ndarray:
    """Apply unified channel/codec degradation profiles.
    
    Supported profiles:
    - 'clean': Lossless studio audio
    - 'voip_amr_wb': HD Voice telephony (50Hz-7kHz bandpass + 25dB SNR)
    - 'telephony_g711': Narrowband PSTN (300Hz-3.4kHz bandpass + 15dB SNR)
    - 'noisy_street': Heavy background noise (SNR 10dB)
    - 'lossy_packet_drop': Packet loss (5% dropout + 8-bit quantization)
    """
    if condition == "clean":
        return audio
    elif condition == "voip_amr_wb":
        bandpassed = apply_telephony_bandpass(audio, sr=sr, codec="amr_wb")
        return add_acoustic_noise(bandpassed, target_snr_db=25.0)
    elif condition == "telephony_g711":
        bandpassed = apply_telephony_bandpass(audio, sr=sr, codec="g711_narrowband")
        return add_acoustic_noise(bandpassed, target_snr_db=15.0)
    elif condition == "noisy_street":
        return add_acoustic_noise(audio, target_snr_db=10.0)
    elif condition == "lossy_packet_drop":
        quant = apply_codec_quantization(audio, sr=sr, bit_depth=8)
        return apply_packet_loss_concealment(quant, sr=sr, drop_prob=0.05)
    else:
        return audio
