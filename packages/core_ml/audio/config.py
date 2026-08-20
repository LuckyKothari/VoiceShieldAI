"""Audio Preprocessing and Feature Extraction Configuration."""

from pydantic import BaseModel, Field


class AudioConfig(BaseModel):
    """Configuration parameters for audio standardization and spectral decomposition."""

    # Audio Signal Properties
    target_sample_rate: int = Field(default=16000, description="Sampling rate in Hz (16kHz standard)")
    window_duration_sec: float = Field(default=3.0, description="Duration of fixed analysis window in seconds")
    hop_duration_sec: float = Field(default=1.5, description="Overlap hop duration for long audio slicing")

    # Spectral Analysis (STFT & Mel Filterbanks)
    n_fft: int = Field(default=1024, description="FFT window length in samples")
    hop_length: int = Field(default=512, description="STFT hop length in samples")
    win_length: int | None = Field(default=None, description="STFT window length (defaults to n_fft)")
    n_mels: int = Field(default=128, description="Number of Mel frequency filterbanks")
    n_mfcc: int = Field(default=20, description="Number of MFCC coefficients")
    f_min: float = Field(default=20.0, description="Minimum frequency in Hz for Mel filterbank")
    f_max: float = Field(default=8000.0, description="Maximum frequency in Hz for Mel filterbank")

    # Signal Diagnostics & Quality Thresholds
    silence_threshold_db: float = Field(default=-60.0, description="Threshold in dB below which audio is flagged as silent")
    min_audio_duration_sec: float = Field(default=0.1, description="Minimum valid audio duration in seconds")

    @property
    def target_num_samples(self) -> int:
        """Target number of raw samples per window."""
        return int(self.target_sample_rate * self.window_duration_sec)


class AudioMetadata(BaseModel):
    """Signal health diagnostics and properties of processed audio."""

    original_sample_rate: int
    duration_seconds: float
    channels: int
    num_chunks: int
    rms_energy_db: float
    estimated_snr_db: float
    is_silent: bool
