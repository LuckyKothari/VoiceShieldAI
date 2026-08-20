"""Unit tests for AudioPreprocessor in-memory decoding, resampling, and padding."""

import io

import numpy as np
import pytest
import soundfile as sf

from packages.core_ml.audio.config import AudioConfig
from packages.core_ml.audio.preprocessor import AudioPreprocessor, AudioProcessingError


def create_synthetic_wav_bytes(
    duration_sec: float = 2.0,
    sample_rate: int = 44100,
    channels: int = 1,
    frequency: float = 440.0,
    amplitude: float = 0.5,
) -> bytes:
    """Generate in-memory WAV audio bytes for testing without writing to disk."""
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    signal = amplitude * np.sin(2 * np.pi * frequency * t)

    if channels > 1:
        signal = np.stack([signal] * channels, axis=1)

    buffer = io.BytesIO()
    sf.write(buffer, signal, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_decode_valid_wav_bytes() -> None:
    """Verify in-memory decoding returns correct shape, sample rate, and mono channel."""
    preprocessor = AudioPreprocessor()
    wav_bytes = create_synthetic_wav_bytes(duration_sec=1.5, sample_rate=44100, channels=1)

    audio, sr, channels = preprocessor.decode_bytes(wav_bytes)
    assert sr == 44100
    assert channels == 1
    assert len(audio) == int(1.5 * 44100)
    assert np.max(np.abs(audio)) > 0.0


def test_stereo_to_mono_downmixing() -> None:
    """Ensure stereo 2-channel audio is downmixed to a 1D mono array."""
    preprocessor = AudioPreprocessor()
    stereo_bytes = create_synthetic_wav_bytes(duration_sec=1.0, sample_rate=22050, channels=2)

    audio, sr, channels = preprocessor.decode_bytes(stereo_bytes)
    assert sr == 22050
    assert channels == 2
    assert audio.ndim == 1


def test_invalid_and_corrupt_audio_rejection() -> None:
    """Verify that corrupt or empty audio payloads raise AudioProcessingError."""
    preprocessor = AudioPreprocessor()

    with pytest.raises(AudioProcessingError):
        preprocessor.decode_bytes(b"")

    with pytest.raises(AudioProcessingError):
        preprocessor.decode_bytes(b"RIFF" + b"\x00" * 10)


def test_resampling_to_16khz() -> None:
    """Verify audio at 48kHz is resampled to 16kHz."""
    config = AudioConfig(target_sample_rate=16000)
    preprocessor = AudioPreprocessor(config)

    wav_bytes = create_synthetic_wav_bytes(duration_sec=2.0, sample_rate=48000)
    chunks, metadata = preprocessor.preprocess(wav_bytes)

    assert metadata.original_sample_rate == 48000
    assert len(chunks) == 1
    assert len(chunks[0]) == 16000 * 3  # Padded to 3s window (48000 samples)


def test_short_audio_reflection_padding() -> None:
    """Verify audio shorter than 3s (e.g. 1s) is padded to exactly 48,000 samples."""
    preprocessor = AudioPreprocessor()
    short_wav = create_synthetic_wav_bytes(duration_sec=1.0, sample_rate=16000)

    chunks, metadata = preprocessor.preprocess(short_wav)
    assert metadata.num_chunks == 1
    assert len(chunks[0]) == 48000


def test_long_audio_sliding_window_chunking() -> None:
    """Verify audio longer than 3s (e.g. 5.5s) produces overlapping 3s chunks."""
    preprocessor = AudioPreprocessor()
    long_wav = create_synthetic_wav_bytes(duration_sec=5.5, sample_rate=16000)

    chunks, metadata = preprocessor.preprocess(long_wav)
    assert metadata.num_chunks > 1
    for chunk in chunks:
        assert len(chunk) == 48000


def test_silence_detection() -> None:
    """Verify dead-air silence is accurately detected and flagged."""
    preprocessor = AudioPreprocessor()
    silent_wav = create_synthetic_wav_bytes(duration_sec=2.0, sample_rate=16000, amplitude=0.0)

    chunks, metadata = preprocessor.preprocess(silent_wav)
    assert metadata.is_silent is True
    assert metadata.rms_energy_db < -60.0
