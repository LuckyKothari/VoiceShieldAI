"""Spectral Feature Extraction Pipeline for VocalShield AI."""

from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np

from packages.core_ml.audio.config import AudioConfig, AudioMetadata


@dataclass
class AudioFeatureBatch:
    """Batch container for multi-representation spectral features."""

    mel_spectrograms: np.ndarray  # Shape: (B, 1, n_mels, time_frames)
    mfccs: np.ndarray  # Shape: (B, 3 * n_mfcc, time_frames)
    linear_spectrograms: np.ndarray  # Shape: (B, 1, 1 + n_fft//2, time_frames)
    metadata: AudioMetadata

    @property
    def batch_size(self) -> int:
        return int(self.mel_spectrograms.shape[0])

    def to_torch(self) -> dict[str, Any]:
        """Convert numpy feature arrays to PyTorch tensors (if torch is installed)."""
        try:
            import torch

            return {
                "mel_spectrograms": torch.from_numpy(self.mel_spectrograms).float(),
                "mfccs": torch.from_numpy(self.mfccs).float(),
                "linear_spectrograms": torch.from_numpy(self.linear_spectrograms).float(),
            }
        except ImportError as e:
            raise RuntimeError("PyTorch is not available to convert feature batch to tensors.") from e


class SpectrogramExtractor:
    """Vectorized spectral feature extractor computing Log-Mel, MFCCs, and Linear STFTs."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()

    def compute_mel_spectrogram(self, chunk: np.ndarray) -> np.ndarray:
        """Compute normalized Log-Mel Spectrogram.

        Returns:
            2D array of shape (n_mels, time_frames).
        """
        # Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=chunk,
            sr=self.config.target_sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            n_mels=self.config.n_mels,
            fmin=self.config.f_min,
            fmax=self.config.f_max,
            power=2.0,
        )

        # Convert power to decibels (dB)
        log_mel = librosa.power_to_db(mel_spec, ref=np.max, top_db=80.0)

        # Standardize (Zero-mean, Unit-variance) per frequency bin
        mean = np.mean(log_mel, axis=1, keepdims=True)
        std = np.std(log_mel, axis=1, keepdims=True) + 1e-6
        norm_mel = (log_mel - mean) / std

        return norm_mel.astype(np.float32)

    def compute_mfcc_with_deltas(self, chunk: np.ndarray) -> np.ndarray:
        """Compute static MFCCs + Delta + Delta-Delta dynamic transitions.

        Returns:
            2D array of shape (3 * n_mfcc, time_frames), default (60, T).
        """
        # Static MFCCs
        mfcc = librosa.feature.mfcc(
            y=chunk,
            sr=self.config.target_sample_rate,
            n_mfcc=self.config.n_mfcc,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            fmin=self.config.f_min,
            fmax=self.config.f_max,
        )

        # First Derivative (Velocity / Delta)
        delta_mfcc = librosa.feature.delta(mfcc, order=1)

        # Second Derivative (Acceleration / Delta-Delta)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)

        # Stack into 60-channel feature map
        combined = np.vstack([mfcc, delta_mfcc, delta2_mfcc])

        # Feature normalization
        mean = np.mean(combined, axis=1, keepdims=True)
        std = np.std(combined, axis=1, keepdims=True) + 1e-6
        norm_mfcc = (combined - mean) / std

        return norm_mfcc.astype(np.float32)

    def compute_linear_spectrogram(self, chunk: np.ndarray) -> np.ndarray:
        """Compute high-resolution Linear STFT Power Spectrogram for micro-artifact detection.

        Returns:
            2D array of shape (1 + n_fft//2, time_frames), default (513, T).
        """
        stft = librosa.stft(
            y=chunk,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
        )
        magnitude = np.abs(stft) ** 2.0
        log_stft = librosa.power_to_db(magnitude, ref=np.max, top_db=80.0)

        # Standardize
        mean = np.mean(log_stft, axis=1, keepdims=True)
        std = np.std(log_stft, axis=1, keepdims=True) + 1e-6
        norm_stft = (log_stft - mean) / std

        return norm_stft.astype(np.float32)

    def extract_features(
        self, chunks: list[np.ndarray], metadata: AudioMetadata
    ) -> AudioFeatureBatch:
        """Extract all multi-representation spectral features across batch chunks."""
        if not chunks:
            raise ValueError("No audio chunks provided for feature extraction.")

        mel_list: list[np.ndarray] = []
        mfcc_list: list[np.ndarray] = []
        linear_list: list[np.ndarray] = []

        for chunk in chunks:
            # Mel Spectrogram: (1, n_mels, T)
            mel = self.compute_mel_spectrogram(chunk)
            mel_list.append(mel[np.newaxis, ...])

            # MFCC + Deltas: (3 * n_mfcc, T)
            mfcc_feat = self.compute_mfcc_with_deltas(chunk)
            mfcc_list.append(mfcc_feat)

            # Linear Spectrogram: (1, 513, T)
            linear = self.compute_linear_spectrogram(chunk)
            linear_list.append(linear[np.newaxis, ...])

        mel_batch = np.stack(mel_list, axis=0)  # (B, 1, n_mels, T)
        mfcc_batch = np.stack(mfcc_list, axis=0)  # (B, 60, T)
        linear_batch = np.stack(linear_list, axis=0)  # (B, 1, 513, T)

        return AudioFeatureBatch(
            mel_spectrograms=mel_batch,
            mfccs=mfcc_batch,
            linear_spectrograms=linear_batch,
            metadata=metadata,
        )
