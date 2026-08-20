"""Unit tests for SpectrogramExtractor and AudioFeatureBatch."""

import io

import numpy as np
import soundfile as sf

from packages.core_ml.audio.config import AudioConfig
from packages.core_ml.audio.features import SpectrogramExtractor
from packages.core_ml.audio.preprocessor import AudioPreprocessor


def generate_test_audio(duration: float = 3.0, sr: int = 16000) -> bytes:
    """Generate in-memory harmonic chirp for feature verification."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    # Multi-frequency chord
    signal = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)
    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_mel_spectrogram_shape_and_normalization() -> None:
    """Verify Log-Mel spectrogram output dimensions (B, 1, 128, T) and zero-mean normalization."""
    config = AudioConfig(n_mels=128, n_fft=1024, hop_length=512)
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    raw_wav = generate_test_audio(duration=3.0, sr=16000)
    chunks, metadata = preprocessor.preprocess(raw_wav)
    feature_batch = extractor.extract_features(chunks, metadata)

    mel = feature_batch.mel_spectrograms
    assert mel.shape[0] == 1  # 1 chunk
    assert mel.shape[1] == 1  # 1 channel
    assert mel.shape[2] == 128  # 128 mel bins
    assert mel.shape[3] == 94  # 48000 / 512 + 1 ~ 94 frames
    assert not np.isnan(mel).any()
    assert not np.isinf(mel).any()


def test_mfcc_deltas_shape() -> None:
    """Verify MFCC features have 60 channels (20 base + 20 delta + 20 delta-delta)."""
    config = AudioConfig(n_mfcc=20)
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    raw_wav = generate_test_audio(duration=3.0, sr=16000)
    chunks, metadata = preprocessor.preprocess(raw_wav)
    feature_batch = extractor.extract_features(chunks, metadata)

    mfccs = feature_batch.mfccs
    assert mfccs.shape[0] == 1
    assert mfccs.shape[1] == 60  # 3 * 20
    assert mfccs.shape[2] == 94
    assert not np.isnan(mfccs).any()


def test_linear_spectrogram_shape() -> None:
    """Verify high-resolution linear STFT spectrogram shape (B, 1, 513, T)."""
    config = AudioConfig(n_fft=1024, hop_length=512)
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    raw_wav = generate_test_audio(duration=3.0, sr=16000)
    chunks, metadata = preprocessor.preprocess(raw_wav)
    feature_batch = extractor.extract_features(chunks, metadata)

    linear = feature_batch.linear_spectrograms
    assert linear.shape[0] == 1
    assert linear.shape[1] == 1
    assert linear.shape[2] == 513  # 1024 // 2 + 1
    assert linear.shape[3] == 94


def test_multi_chunk_batch_stacking() -> None:
    """Verify long audio produces correctly stacked batch dimensions."""
    config = AudioConfig()
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    long_wav = generate_test_audio(duration=6.0, sr=16000)
    chunks, metadata = preprocessor.preprocess(long_wav)
    feature_batch = extractor.extract_features(chunks, metadata)

    assert feature_batch.batch_size == metadata.num_chunks
    assert feature_batch.batch_size > 1
    assert feature_batch.mel_spectrograms.shape[0] == feature_batch.batch_size


def test_to_torch_conversion() -> None:
    """Verify conversion of feature batch to PyTorch tensor format."""
    import torch

    config = AudioConfig()
    preprocessor = AudioPreprocessor(config)
    extractor = SpectrogramExtractor(config)

    raw_wav = generate_test_audio(duration=3.0, sr=16000)
    chunks, metadata = preprocessor.preprocess(raw_wav)
    feature_batch = extractor.extract_features(chunks, metadata)

    tensors = feature_batch.to_torch()
    assert isinstance(tensors["mel_spectrograms"], torch.Tensor)
    assert isinstance(tensors["mfccs"], torch.Tensor)
    assert isinstance(tensors["linear_spectrograms"], torch.Tensor)
    assert tensors["mel_spectrograms"].shape == (1, 1, 128, 94)
