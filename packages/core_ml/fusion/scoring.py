"""Mathematical Trust Scoring and Multi-Modal Decision Fusion Module."""

import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from packages.core_ml.audio.classifier import VoicePrediction
from packages.core_ml.fusion.config import FusionConfig
from packages.core_ml.liveness.engine import LivenessResult
from packages.core_ml.vision.classifier import ImagePrediction

ThreatLevel = Literal["VERIFIED_HUMAN", "SUSPICIOUS_LOW_CONFIDENCE", "AI_GENERATED_THREAT", "HIGH_RISK_SPOOF"]


class TrustScoreResult(BaseModel):
    """Complete calibrated multi-modal trust assessment result."""

    human_trust_score: float = Field(..., ge=0.0, le=100.0, description="Calibrated Human Authenticity percentage (%)")
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0, description="Calibrated AI Synthetic Threat percentage (%)")
    threat_level: ThreatLevel
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall decision confidence interval score")
    threat_indicators: list[str] = Field(default_factory=list, description="Actionable anomaly indicator flags")
    modality_weights: dict[str, float] = Field(default_factory=dict, description="Dynamic weights allocated per modality")
    voice_prediction: VoicePrediction | None = None
    image_prediction: ImagePrediction | None = None
    liveness_result: LivenessResult | None = None
    fusion_latency_ms: float = Field(..., description="Mathematical fusion computation latency in milliseconds")


class TrustScoreCalculator:
    """Computes dynamic reliability weights, fused synthetic probabilities, and threat levels."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()

    def calculate(
        self,
        voice_pred: VoicePrediction | None = None,
        image_pred: ImagePrediction | None = None,
        liveness_res: LivenessResult | None = None,
    ) -> TrustScoreResult:
        """Fuse available modality predictions into a unified TrustScoreResult."""
        t0 = time.perf_counter()

        if voice_pred is None and image_pred is None and liveness_res is None:
            raise ValueError("At least one prediction or liveness result must be provided to calculate trust score.")

        weights: dict[str, float] = {}
        weighted_synthetic_sum = 0.0
        indicators: list[str] = []

        # 1. Voice Modality Weighting
        if voice_pred is not None:
            snr = voice_pred.metadata.estimated_snr_db
            duration = voice_pred.metadata.duration_seconds
            snr_factor = float(np.clip(max(0.1, snr) / self.config.nominal_snr_db, 0.2, 1.0))
            duration_factor = float(np.clip(duration / self.config.min_audio_duration_nominal_sec, 0.5, 1.0))
            w_voice = self.config.base_voice_weight * snr_factor * duration_factor
            weights["voice"] = round(w_voice, 4)
            weighted_synthetic_sum += w_voice * voice_pred.synthetic_probability

            if voice_pred.synthetic_probability >= 0.65:
                indicators.append("VOCAL_CLONE_SYNTHETIC_TIMBRE_DETECTED")
            elif voice_pred.synthetic_probability >= 0.35:
                indicators.append("ELEVATED_ACOUSTIC_FREQUENCY_ANOMALIES")

            if snr < 6.0:
                indicators.append("LOW_AUDIO_SIGNAL_TO_NOISE_RATIO")

        # 2. Vision Modality Weighting
        if image_pred is not None:
            face_factor = 1.0 if image_pred.face_detected else self.config.non_face_weight_multiplier
            w_image = self.config.base_image_weight * face_factor
            weights["image"] = round(w_image, 4)
            weighted_synthetic_sum += w_image * image_pred.synthetic_probability

            if image_pred.synthetic_probability >= 0.65:
                indicators.append("FACIAL_FORGERY_PIXEL_ANOMALY_DETECTED")
            elif image_pred.synthetic_probability >= 0.35:
                indicators.append("ELEVATED_SPATIAL_LAPLACIAN_GRADIENT_ANOMALIES")

            if not image_pred.face_detected:
                indicators.append("NON_FACIAL_MEDIA_FALLBACK")

        # 3. Liveness Modality Weighting (Physical Biological Anchor)
        if liveness_res is not None:
            w_liveness = self.config.base_liveness_weight
            weights["liveness"] = round(w_liveness, 4)
            # Biological liveness inverted to synthetic threat score
            synthetic_liveness_threat = 1.0 - liveness_res.liveness_score
            weighted_synthetic_sum += w_liveness * synthetic_liveness_threat

            if liveness_res.liveness_score < 0.35:
                indicators.append("ABSENT_PHYSIOLOGICAL_LIVENESS_SIGNATURE")
            elif not liveness_res.is_biologically_live:
                indicators.append("BORDERLINE_BIOLOGICAL_LIVENESS")

        # Normalize weights to 100%
        total_weight = sum(weights.values())
        if total_weight > 0:
            fused_synthetic_prob = weighted_synthetic_sum / total_weight
            normalized_weights = {k: round(v / total_weight, 4) for k, v in weights.items()}
        else:
            fused_synthetic_prob = 0.5
            normalized_weights = {}

        fused_synthetic_prob = float(np.clip(fused_synthetic_prob, 0.0, 1.0))
        synthetic_threat_score = round(fused_synthetic_prob * 100.0, 2)
        human_trust_score = round((1.0 - fused_synthetic_prob) * 100.0, 2)

        # 4. Decision Confidence Interval
        # Agreement metric between active modalities
        active_scores = []
        if voice_pred:
            active_scores.append(voice_pred.synthetic_probability)
        if image_pred:
            active_scores.append(image_pred.synthetic_probability)
        if liveness_res:
            active_scores.append(1.0 - liveness_res.liveness_score)

        if len(active_scores) > 1:
            dispersion = float(np.std(active_scores))
            agreement = max(0.0, 1.0 - dispersion * 2.0)
        else:
            agreement = 0.85

        polarity = abs(fused_synthetic_prob - 0.5) * 2.0
        confidence = round(float(np.clip(0.60 * polarity + 0.40 * agreement, 0.10, 1.0)), 4)

        # 5. Threat Level Decision Classification
        liveness_val = liveness_res.liveness_score if liveness_res else 0.5
        voice_val = voice_pred.synthetic_probability if voice_pred else 0.0
        image_val = image_pred.synthetic_probability if image_pred else 0.0

        threat_level: ThreatLevel
        if (
            human_trust_score < self.config.ai_threat_threshold
            or (voice_val >= 0.85 and liveness_val < 0.25)
            or (image_val >= 0.85 and liveness_val < 0.25)
        ):
            threat_level = "HIGH_RISK_SPOOF"
        elif human_trust_score < self.config.suspicious_threshold:
            threat_level = "AI_GENERATED_THREAT"
        elif human_trust_score < self.config.verified_human_threshold or liveness_val < 0.40:
            threat_level = "SUSPICIOUS_LOW_CONFIDENCE"
        else:
            threat_level = "VERIFIED_HUMAN"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TrustScoreResult(
            human_trust_score=human_trust_score,
            synthetic_threat_score=synthetic_threat_score,
            threat_level=threat_level,
            confidence=confidence,
            threat_indicators=indicators,
            modality_weights=normalized_weights,
            voice_prediction=voice_pred,
            image_prediction=image_pred,
            liveness_result=liveness_res,
            fusion_latency_ms=round(elapsed_ms, 2),
        )
