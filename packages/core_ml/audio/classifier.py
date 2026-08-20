"""Voice Anti-Spoofing Classifier Pipeline for VocalShield AI."""

import time
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from packages.core_ml.audio.config import AudioConfig, AudioMetadata
from packages.core_ml.audio.features import SpectrogramExtractor
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN
from packages.core_ml.audio.preprocessor import AudioPreprocessor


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
        device: str = "cpu",
    ) -> None:
        self.config = config or AudioConfig()
        self.device = torch.device(device)
        self.preprocessor = AudioPreprocessor(self.config)
        self.extractor = SpectrogramExtractor(self.config)

        if model is None:
            self.model = DualBranchSpectrogramCNN().to(self.device)
            self.model.eval()
        else:
            self.model = model.to(self.device)
            self.model.eval()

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
        torch_tensors = feature_batch.to_torch()

        mel_tensor = torch_tensors["mel_spectrograms"].to(self.device)
        linear_tensor = torch_tensors["linear_spectrograms"].to(self.device)

        # Step 3: Neural Model Inference
        with torch.no_grad():
            chunk_probs = self.model.predict_proba(mel_tensor, linear_tensor).cpu().numpy().flatten()

        chunk_scores_list = [round(float(p), 4) for p in chunk_probs]

        # Step 4: Multi-Chunk Score Aggregation (Weighted combination of mean & max anomaly)
        mean_score = float(np.mean(chunk_probs))
        max_score = float(np.max(chunk_probs))
        synthetic_prob = 0.6 * mean_score + 0.4 * max_score
        synthetic_prob = float(np.clip(synthetic_prob, 0.0, 1.0))
        human_prob = 1.0 - synthetic_prob

        # Step 5: Threat Categorization
        classification: Literal["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_CLONE"]
        if synthetic_prob < 0.30:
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
