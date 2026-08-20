"""In-Memory Audio Preprocessor for VocalShield AI."""

import io
import math
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf

from packages.core_ml.audio.config import AudioConfig, AudioMetadata


class AudioProcessingError(Exception):
    """Raised when audio decoding, validation, or processing fails."""


class AudioPreprocessor:
    """Standardizes arbitrary audio streams into normalized, fixed-duration chunks."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()

    def decode_bytes(self, audio_bytes: bytes) -> tuple[np.ndarray, int, int]:
        """Decode raw audio byte stream in-memory into float32 array.

        Returns:
            Tuple of (audio_array, sample_rate, num_channels).
        """
        if not audio_bytes or len(audio_bytes) < 44:  # Minimum standard header size
            raise AudioProcessingError("Audio payload is empty or too short to contain a valid header.")

        try:
            buffer: BinaryIO = io.BytesIO(audio_bytes)
            data, sample_rate = sf.read(buffer, dtype="float32", always_2d=True)
        except Exception as e:
            raise AudioProcessingError(f"Failed to decode in-memory audio buffer: {e}") from e

        num_channels = data.shape[1]
        # Downmix multi-channel to mono via arithmetic mean
        if num_channels > 1:
            mono_data = np.mean(data, axis=1)
        else:
            mono_data = data[:, 0]

        # Prevent inf/nan anomalies
        mono_data = np.nan_to_num(mono_data, nan=0.0, posinf=1.0, neginf=-1.0)
        return mono_data, sample_rate, num_channels

    def resample(self, audio: np.ndarray, orig_sr: int) -> np.ndarray:
        """Resample audio array to target sample rate (16kHz)."""
        target_sr = self.config.target_sample_rate
        if orig_sr == target_sr:
            return audio.astype(np.float32)

        try:
            resampled = librosa.resample(
                audio,
                orig_sr=orig_sr,
                target_sr=target_sr,
                res_type="soxr_vhq",
            )
            return resampled.astype(np.float32)
        except Exception as e:
            raise AudioProcessingError(f"Resampling failed from {orig_sr}Hz to {target_sr}Hz: {e}") from e

    def calculate_diagnostics(self, audio: np.ndarray) -> tuple[float, float, bool]:
        """Compute RMS energy, estimated SNR, and silence detection flag."""
        if len(audio) == 0:
            return -100.0, 0.0, True

        # RMS Energy in dBFS
        rms = np.sqrt(np.mean(np.square(audio)) + 1e-12)
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))

        # Frame-wise energy estimation for SNR
        frame_len = min(len(audio), 512)
        num_frames = max(1, len(audio) // frame_len)
        reshaped = audio[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_energies = np.mean(np.square(reshaped), axis=1) + 1e-12

        signal_floor = np.percentile(frame_energies, 90)
        noise_floor = np.percentile(frame_energies, 10)
        snr_ratio = signal_floor / max(noise_floor, 1e-12)
        estimated_snr_db = float(10.0 * np.log10(max(snr_ratio, 1.0)))

        is_silent = bool(rms_db < self.config.silence_threshold_db)
        return round(rms_db, 2), round(estimated_snr_db, 2), is_silent

    def segment_and_pad(self, audio: np.ndarray) -> list[np.ndarray]:
        """Slice or pad normalized audio into fixed target-sample-length chunks."""
        target_len = self.config.target_num_samples
        audio_len = len(audio)

        if audio_len == 0:
            raise AudioProcessingError("Cannot segment empty audio array.")

        # If audio is shorter than target window, apply reflection padding
        if audio_len < target_len:
            pad_needed = target_len - audio_len
            if audio_len > 1:
                padded = np.pad(audio, (0, pad_needed), mode="reflect")
            else:
                padded = np.pad(audio, (0, pad_needed), mode="constant")
            return [padded.astype(np.float32)]

        # If exact match
        if audio_len == target_len:
            return [audio.astype(np.float32)]

        # If longer than target window, perform sliding window chunking
        hop_len = int(self.config.target_sample_rate * self.config.hop_duration_sec)
        chunks: list[np.ndarray] = []
        num_steps = math.ceil((audio_len - target_len) / hop_len) + 1

        for step in range(num_steps):
            start = step * hop_len
            end = start + target_len
            if end <= audio_len:
                chunks.append(audio[start:end].astype(np.float32))
            else:
                # Final trailing chunk padded to target_len
                trailing = audio[start:]
                pad_needed = target_len - len(trailing)
                padded_trailing = np.pad(trailing, (0, pad_needed), mode="constant")
                chunks.append(padded_trailing.astype(np.float32))
                break

        return chunks

    def preprocess(self, audio_bytes: bytes) -> tuple[list[np.ndarray], AudioMetadata]:
        """Complete in-memory preprocessing pipeline.

        Returns:
            Tuple of (list_of_3s_audio_chunks, AudioMetadata).
        """
        raw_audio, orig_sr, channels = self.decode_bytes(audio_bytes)
        duration_sec = len(raw_audio) / orig_sr

        if duration_sec < self.config.min_audio_duration_sec:
            raise AudioProcessingError(
                f"Audio duration ({duration_sec:.2f}s) is below minimum threshold ({self.config.min_audio_duration_sec}s)."
            )

        # Standardize sample rate to 16kHz
        standardized_audio = self.resample(raw_audio, orig_sr=orig_sr)

        # Signal Diagnostics
        rms_db, snr_db, is_silent = self.calculate_diagnostics(standardized_audio)

        # Chunk / Pad
        chunks = self.segment_and_pad(standardized_audio)

        metadata = AudioMetadata(
            original_sample_rate=orig_sr,
            duration_seconds=round(duration_sec, 3),
            channels=channels,
            num_chunks=len(chunks),
            rms_energy_db=rms_db,
            estimated_snr_db=snr_db,
            is_silent=is_silent,
        )

        return chunks, metadata
