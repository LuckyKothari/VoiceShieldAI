import logging
import os
from pathlib import Path
import time
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import BaseModel, Field

try:
    import torch
except (ImportError, OSError):
    torch = None

from packages.core_ml.audio.config import AudioConfig, AudioMetadata
from packages.core_ml.audio.features import SpectrogramExtractor
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN
from packages.core_ml.audio.preprocessor import AudioPreprocessor

logger = logging.getLogger("vocalshield.audio")

DEFAULT_DETECTOR_PATH = Path(__file__).parent / "models" / "weights" / "voice_spoof_detector.joblib"
DEFAULT_WEIGHTS_PATH = Path(__file__).parent / "models" / "weights" / "voice_spoof_cnn.pt"


from scipy.signal import correlate
import librosa


def extract_acoustic_fingerprint(chunk: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract 174-dimensional multi-vocoder acoustic feature vector.

    Includes:
    - Pitch / F0 prosody dynamics & micro-tremor jitter (Autocorrelation)
    - High-frequency harmonic balance (LF/HF energy ratio)
    - Linear Frequency Cepstral Coefficients (LFCCs, 30 linear bands)
    - Spectral contrast, rolloff, centroid, and flatness
    - Mel spectrogram band statistics
    """
    if len(chunk) < 16000:
        chunk = np.pad(chunk, (0, 16000 - len(chunk)), mode="reflect" if len(chunk) > 1 else "constant")
    elif len(chunk) > 48000:
        chunk = chunk[:48000]

    if np.max(np.abs(chunk)) > 0:
        chunk = chunk / (np.max(np.abs(chunk)) + 1e-6)

    # 1. Pitch / F0 dynamics via Autocorrelation
    min_lag = int(sr / 400)
    max_lag = int(sr / 60)
    frame_len, hop = 512, 256
    num_frames = (len(chunk) - frame_len) // hop
    pitches = []
    for i in range(max(1, num_frames)):
        frame = chunk[i * hop : i * hop + frame_len]
        if np.std(frame) < 1e-4:
            continue
        corr = correlate(frame, frame, mode="full")[frame_len - 1 :]
        windowed = corr[min_lag:max_lag]
        if len(windowed) > 0 and np.max(windowed) > 0.25 * corr[0]:
            pitch = sr / (min_lag + np.argmax(windowed))
            pitches.append(pitch)

    if len(pitches) > 3:
        p_arr = np.array(pitches)
        f0_mean = float(np.mean(p_arr))
        f0_std = float(np.std(p_arr))
        f0_range = float(np.max(p_arr) - np.min(p_arr))
        jitter = float(np.mean(np.abs(np.diff(p_arr))) / (f0_mean + 1e-6))
        voiced_ratio = float(len(pitches) / max(1, num_frames))
    else:
        f0_mean, f0_std, f0_range, jitter, voiced_ratio = 150.0, 0.0, 0.0, 0.0, 0.0

    pitch_features = np.array([f0_mean, f0_std, f0_range, jitter, voiced_ratio], dtype=np.float32)

    # 2. STFT and High-Frequency Energy Ratio
    stft = np.abs(librosa.stft(chunk, n_fft=1024, hop_length=256))
    power_stft = stft ** 2

    total_energy = np.sum(power_stft) + 1e-12
    hf_energy = np.sum(power_stft[256:])
    lf_energy = np.sum(power_stft[:128])
    hf_ratio = float(hf_energy / total_energy)
    lf_ratio = float(lf_energy / total_energy)
    hf_lf_ratio = float(hf_energy / (lf_energy + 1e-12))

    # 3. Linear Filterbanks & LFCCs (30 linear bands)
    n_filterbanks = 30
    n_fft_bins = 513
    linear_fbank = np.zeros((n_filterbanks, n_fft_bins), dtype=np.float32)
    bin_centers = np.linspace(0, n_fft_bins - 1, n_filterbanks + 2, dtype=int)
    for i in range(n_filterbanks):
        left, center, right = bin_centers[i], bin_centers[i + 1], bin_centers[i + 2]
        if center > left:
            linear_fbank[i, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            linear_fbank[i, center:right] = (right - np.arange(center, right)) / (right - center)

    fbank_energies = np.dot(linear_fbank, power_stft) + 1e-12
    log_fbank = np.log(fbank_energies)

    lfcc = librosa.feature.mfcc(S=log_fbank, n_mfcc=20, dct_type=2, norm="ortho")
    d_lfcc = librosa.feature.delta(lfcc, order=1)
    lfcc_stats = np.concatenate([
        np.mean(lfcc, axis=1), np.std(lfcc, axis=1),
        np.mean(d_lfcc, axis=1), np.std(d_lfcc, axis=1),
    ])

    # 4. Standard Spectral Descriptors
    centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=stft)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(chunk, hop_length=256)[0]
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)

    spectral_desc = np.array([
        hf_ratio, lf_ratio, hf_lf_ratio,
        np.mean(centroid), np.std(centroid),
        np.mean(flatness), np.std(flatness),
        np.mean(rolloff), np.std(rolloff),
        np.mean(zcr), np.std(zcr),
        *np.mean(contrast, axis=1), *np.std(contrast, axis=1),
    ], dtype=np.float32)

    # 5. Mel Spectrogram (32 bands)
    mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=32, n_fft=1024, hop_length=512)
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    mel_stats = np.concatenate([np.mean(log_mel, axis=1), np.std(log_mel, axis=1)])

    return np.concatenate([pitch_features, spectral_desc, lfcc_stats, mel_stats]).astype(np.float32)


class VoicePrediction(BaseModel):
    """Calibrated prediction output for voice anti-spoofing analysis."""

    synthetic_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of AI-generated synthetic voice")
    human_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of authentic human voice")
    classification: Literal["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_CLONE"]
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model prediction confidence score")
    inference_latency_ms: float = Field(..., description="End-to-end inference latency in milliseconds")
    chunk_scores: list[float] = Field(default_factory=list, description="Per-chunk synthetic probability scores")
    metadata: AudioMetadata


class VoiceSpoofClassifier:
    """Unified voice anti-spoofing classifier combining preprocessing, feature extraction, and neural scoring."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        model: DualBranchSpectrogramCNN | None = None,
        weights_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or AudioConfig()
        self.device = torch.device(device) if torch is not None else "cpu"
        self.preprocessor = AudioPreprocessor(self.config)
        self.extractor = SpectrogramExtractor(self.config)
        self.detector: Any | None = None

        # 1. Load trained ensemble/gradient boosting detector if available
        effective_detector = Path(weights_path) if weights_path and str(weights_path).endswith(".joblib") else DEFAULT_DETECTOR_PATH
        if effective_detector.is_file():
            try:
                self.detector = joblib.load(str(effective_detector))
                logger.info("Loaded trained voice spoof detector model from %s", effective_detector)
            except Exception as exc:
                logger.warning("Failed to load detector model from %s: %s", effective_detector, exc)

        # 2. Neural CNN Model Initialization
        if model is None:
            self.model = DualBranchSpectrogramCNN().to(self.device)
            effective_weights = Path(weights_path) if weights_path and str(weights_path).endswith(".pt") else DEFAULT_WEIGHTS_PATH
            if effective_weights.is_file():
                try:
                    self.model.load_weights(str(effective_weights), map_location=self.device)
                    logger.info("Loaded voice anti-spoofing model checkpoint from %s", effective_weights)
                except Exception as exc:
                    logger.debug("Torch weights not loaded from %s: %s", effective_weights, exc)
            self.model.eval()
        else:
            self.model = model.to(self.device)
            self.model.eval()

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model checkpoint to disk."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if str(target_path).endswith(".joblib") and self.detector is not None:
            joblib.dump(self.detector, str(target_path))
        else:
            self.model.save_weights(str(target_path))
        logger.info("Saved model checkpoint to %s", target_path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Load model checkpoint from disk."""
        target_path = Path(path)
        if str(target_path).endswith(".joblib"):
            self.detector = joblib.load(str(target_path))
        else:
            self.model.load_weights(str(target_path), map_location=self.device)
            self.model.eval()
        logger.info("Loaded model checkpoint from %s", target_path)

    def predict(self, audio_bytes: bytes) -> VoicePrediction:
        """Run end-to-end in-memory audio deepfake detection.

        Args:
            audio_bytes: In-memory byte buffer of audio file (WAV, PCM, MP3).

        Returns:
            VoicePrediction containing calibrated Trust Scores and threat classifications.
        """
        t0 = time.perf_counter()

        # Step 1: In-Memory Preprocessing
        chunks, metadata = self.preprocessor.preprocess(audio_bytes)

        # Handle dead-air / silence edge case
        if metadata.is_silent:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return VoicePrediction(
                synthetic_probability=0.0,
                human_probability=1.0,
                classification="AUTHENTIC",
                confidence=1.0,
                inference_latency_ms=round(elapsed_ms, 2),
                chunk_scores=[0.0] * len(chunks),
                metadata=metadata,
            )

        # Step 2: Spectral Feature Extraction
        feature_batch = self.extractor.extract_features(chunks, metadata)

        # Step 3: Model Inference (Trained Detector or Neural Dual-Branch CNN)
        chunk_scores: list[float] = []

        if self.detector is not None:
            n_in = getattr(self.detector, "n_features_in_", 174)
            if n_in == 174:
                for chunk in chunks:
                    vec = extract_acoustic_fingerprint(chunk, sr=self.config.target_sample_rate).reshape(1, -1)
                    prob = float(self.detector.predict_proba(vec)[0, 1])
                    chunk_scores.append(prob)
            else:
                for mel, linear in zip(feature_batch.mel_spectrograms, feature_batch.linear_spectrograms):
                    mel_mean = np.mean(mel, axis=-1).flatten()
                    mel_std = np.std(mel, axis=-1).flatten()
                    mel_max = np.max(mel, axis=-1).flatten()
                    linear_mean = np.mean(linear, axis=-1).flatten()
                    linear_std = np.std(linear, axis=-1).flatten()
                    linear_max = np.max(linear, axis=-1).flatten()
                    vec = np.concatenate([mel_mean, mel_std, mel_max, linear_mean, linear_std, linear_max]).reshape(1, -1)
                    prob = float(self.detector.predict_proba(vec)[0, 1])
                    chunk_scores.append(prob)
        else:
            torch_tensors = feature_batch.to_torch()
            mel_tensor = torch_tensors["mel_spectrograms"].to(self.device)
            linear_tensor = torch_tensors["linear_spectrograms"].to(self.device)
            with torch.no_grad():
                probs = self.model.predict_proba(mel_tensor, linear_tensor).cpu().numpy().flatten()
            chunk_scores = [float(p) for p in probs]

        chunk_scores_list = [round(float(p), 4) for p in chunk_scores]

        # Step 4: Multi-Chunk Score Aggregation
        mean_score = float(np.mean(chunk_scores))
        max_score = float(np.max(chunk_scores))
        synthetic_prob = 0.6 * mean_score + 0.4 * max_score
        synthetic_prob = float(np.clip(synthetic_prob, 0.0, 1.0))
        human_prob = 1.0 - synthetic_prob

        # Step 5: Threat Categorization
        classification: Literal["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_CLONE"]
        if synthetic_prob < 0.35:
            classification = "AUTHENTIC"
            confidence = human_prob
        elif synthetic_prob < 0.65:
            classification = "SUSPICIOUS"
            confidence = 1.0 - abs(synthetic_prob - 0.5) * 2.0
        else:
            classification = "SYNTHETIC_CLONE"
            confidence = synthetic_prob

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return VoicePrediction(
            synthetic_probability=round(synthetic_prob, 4),
            human_probability=round(human_prob, 4),
            classification=classification,
            confidence=round(confidence, 4),
            inference_latency_ms=round(elapsed_ms, 2),
            chunk_scores=chunk_scores_list,
            metadata=metadata,
        )
