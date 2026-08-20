"""Acoustic Physiological Liveness Analyzer for Breath & Pause Cadence."""

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

from packages.core_ml.liveness.config import LivenessConfig


class AudioLivenessReport(BaseModel):
    """Diagnostic report on acoustic respiration, pause entropy, and vocal perturbation."""

    breath_cadence_score: float = Field(..., ge=0.0, le=1.0, description="Score for authentic pulmonary inhalation sounds")
    pause_entropy_score: float = Field(..., ge=0.0, le=1.0, description="Entropy score for natural pause intervals")
    vocal_perturbation_score: float = Field(..., ge=0.0, le=1.0, description="Score for involuntary pitch/amplitude micro-jitter")
    overall_audio_liveness: float = Field(..., ge=0.0, le=1.0, description="Combined acoustic biological liveness score")
    detected_breaths: int
    detected_pauses: int


class AcousticLivenessAnalyzer:
    """Extracts involuntary biological respiration and micro-cadence cues from speech audio."""

    def __init__(self, config: LivenessConfig | None = None) -> None:
        self.config = config or LivenessConfig()

    def analyze(self, audio: np.ndarray, sample_rate: int = 16000) -> AudioLivenessReport:
        """Run acoustic liveness analysis on normalized audio array.

        Args:
            audio: 1D normalized float32 audio waveform.
            sample_rate: Audio sample rate in Hz.

        Returns:
            AudioLivenessReport containing biological indicators.
        """
        if len(audio) == 0:
            return AudioLivenessReport(
                breath_cadence_score=0.0,
                pause_entropy_score=0.0,
                vocal_perturbation_score=0.0,
                overall_audio_liveness=0.0,
                detected_breaths=0,
                detected_pauses=0,
            )

        # 1. Respiration & Inhalation Analysis
        breath_score, num_breaths = self._analyze_breath_inhalations(audio, sample_rate)

        # 2. Natural Pause Distribution & Entropy
        pause_score, num_pauses = self._analyze_pause_dynamics(audio, sample_rate)

        # 3. Vocal Micro-Perturbation (Jitter / Shimmer proxy)
        perturb_score = self._analyze_vocal_perturbation(audio)

        # 4. Weighted Combination
        overall = 0.40 * breath_score + 0.35 * pause_score + 0.25 * perturb_score
        overall_clamped = float(np.clip(overall, 0.0, 1.0))

        return AudioLivenessReport(
            breath_cadence_score=round(breath_score, 4),
            pause_entropy_score=round(pause_score, 4),
            vocal_perturbation_score=round(perturb_score, 4),
            overall_audio_liveness=round(overall_clamped, 4),
            detected_breaths=num_breaths,
            detected_pauses=num_pauses,
        )

    def _analyze_breath_inhalations(self, audio: np.ndarray, sr: int) -> tuple[float, int]:
        """Detect subtle broadband friction noise (1.5kHz - 4.5kHz) during inter-speech dips."""
        nyquist = sr * 0.5
        low = min(self.config.breath_band_low_hz / nyquist, 0.9)
        high = min(self.config.breath_band_high_hz / nyquist, 0.95)

        # Bandpass filter for breath friction
        b, a = signal.butter(4, [low, high], btype="band")
        filtered_breath = signal.filtfilt(b, a, audio)

        frame_len = int(0.04 * sr)  # 40ms frame
        hop_len = int(0.02 * sr)  # 20ms hop

        num_frames = (len(audio) - frame_len) // hop_len
        if num_frames <= 0:
            return 0.5, 0

        raw_energies: list[float] = []
        breath_energies: list[float] = []

        for i in range(num_frames):
            start = i * hop_len
            end = start + frame_len
            raw_frame = audio[start:end]
            breath_frame = filtered_breath[start:end]

            raw_e = float(np.mean(raw_frame**2.0) + 1e-12)
            breath_e = float(np.mean(breath_frame**2.0) + 1e-12)

            raw_energies.append(raw_e)
            breath_energies.append(breath_e)

        raw_arr = np.array(raw_energies)
        breath_arr = np.array(breath_energies)

        # Relative breath ratio during quiet frames (between 15th and 50th percentile of volume)
        quiet_mask = (raw_arr >= np.percentile(raw_arr, 15)) & (raw_arr <= np.percentile(raw_arr, 50))
        if not np.any(quiet_mask):
            return 0.5, 0

        breath_ratio = float(np.mean(breath_arr[quiet_mask] / (raw_arr[quiet_mask] + 1e-12)))

        # Inhalation events count
        breath_peaks, _ = signal.find_peaks(breath_arr, height=np.percentile(breath_arr, 75), distance=15)
        num_breaths = int(len(breath_peaks))

        # Authentic human breath ratio in quiet speech pauses typically spans 0.15 - 0.70
        if 0.12 <= breath_ratio <= 0.85:
            score = 0.70 + 0.30 * min(num_breaths / 3.0, 1.0)
        else:
            score = max(0.1, 1.0 - abs(breath_ratio - 0.4) * 2.0)

        return float(np.clip(score, 0.0, 1.0)), num_breaths

    def _analyze_pause_dynamics(self, audio: np.ndarray, sr: int) -> tuple[float, int]:
        """Evaluate pause duration distribution and entropy."""
        frame_len = int(0.03 * sr)
        hop_len = int(0.015 * sr)
        num_frames = (len(audio) - frame_len) // hop_len

        if num_frames < 10:
            return 0.5, 0

        energies_db = []
        for i in range(num_frames):
            frame = audio[i * hop_len : i * hop_len + frame_len]
            rms = np.sqrt(np.mean(frame**2.0) + 1e-12)
            db = 20.0 * np.log10(max(rms, 1e-6))
            energies_db.append(db)

        energies_arr = np.array(energies_db)
        is_pause = energies_arr < self.config.pause_energy_threshold_db

        # Compute lengths of contiguous pause sequences
        pause_lengths_ms: list[float] = []
        current_len = 0
        for p in is_pause:
            if p:
                current_len += 15  # 15ms per hop
            else:
                if self.config.min_pause_duration_ms <= current_len <= self.config.max_pause_duration_ms:
                    pause_lengths_ms.append(current_len)
                current_len = 0

        num_pauses = len(pause_lengths_ms)
        if num_pauses < 2:
            return 0.50, num_pauses

        # Natural speech pause coefficient of variation (CV = std / mean) ~ 0.3 - 0.9
        pause_arr = np.array(pause_lengths_ms, dtype=np.float32)
        cv = float(np.std(pause_arr) / (np.mean(pause_arr) + 1e-6))

        if 0.25 <= cv <= 1.2:
            score = 0.85
        else:
            score = max(0.2, 1.0 - abs(cv - 0.5) * 1.5)

        return float(np.clip(score, 0.0, 1.0)), num_pauses

    def _analyze_vocal_perturbation(self, audio: np.ndarray) -> float:
        """Measure natural spectral flux variance and involuntary micro-jitter."""
        if len(audio) < 1024:
            return 0.5

        # Short-time FFT magnitude
        spec = np.abs(np.fft.rfft(audio[: len(audio) // 512 * 512].reshape(-1, 512), axis=1))
        # Spectral flux: frame-to-frame difference
        flux = np.sqrt(np.sum(np.diff(spec, axis=0) ** 2.0, axis=1) + 1e-12)

        flux_std = float(np.std(flux))
        flux_mean = float(np.mean(flux) + 1e-6)
        flux_cv = flux_std / flux_mean

        # Natural human speech exhibits healthy flux dynamics (CV ~ 0.35 - 1.1)
        if 0.30 <= flux_cv <= 1.3:
            score = 0.80
        else:
            score = max(0.2, 1.0 - abs(flux_cv - 0.6) * 1.2)

        return float(np.clip(score, 0.0, 1.0))
