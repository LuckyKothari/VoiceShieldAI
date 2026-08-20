"""API Request & Response Schemas for Anti-Spoofing & Deepfake Analysis."""

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from packages.core_ml.fusion.scoring import ThreatLevel, TrustScoreResult


class ModalityScoreBreakdown(BaseModel):
    """Sub-modality scoring details."""

    synthetic_probability: float = Field(..., ge=0.0, le=1.0)
    human_probability: float = Field(..., ge=0.0, le=1.0)
    classification: str
    confidence: float
    latency_ms: float


class LivenessScoreBreakdown(BaseModel):
    """Biological liveness scoring details."""

    liveness_score: float = Field(..., ge=0.0, le=1.0)
    is_biologically_live: bool
    diagnostics: dict[str, float] = Field(default_factory=dict)
    latency_ms: float


class AudioAnalysisResponse(BaseModel):
    """Response contract for POST /api/v1/analyze/audio."""

    request_id: str = Field(default_factory=lambda: f"req_aud_{uuid.uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    human_trust_score: float = Field(..., ge=0.0, le=100.0, description="Authentic Human Voice Trust %")
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0, description="Synthetic AI Voice Clone Threat %")
    threat_level: ThreatLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    threat_indicators: list[str] = Field(default_factory=list)
    voice_details: ModalityScoreBreakdown
    liveness_details: LivenessScoreBreakdown | None = None
    processing_latency_ms: float


class ImageAnalysisResponse(BaseModel):
    """Response contract for POST /api/v1/analyze/image."""

    request_id: str = Field(default_factory=lambda: f"req_img_{uuid.uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    human_trust_score: float = Field(..., ge=0.0, le=100.0, description="Authentic Human Image Trust %")
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0, description="AI Deepfake/GAN Threat %")
    threat_level: ThreatLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    face_detected: bool
    bounding_box: tuple[int, int, int, int] | None = None
    anomaly_heatmap_grid: list[list[float]] = Field(default_factory=list)
    threat_indicators: list[str] = Field(default_factory=list)
    image_details: ModalityScoreBreakdown
    liveness_details: LivenessScoreBreakdown | None = None
    processing_latency_ms: float


class MultiModalAnalysisResponse(BaseModel):
    """Response contract for POST /api/v1/analyze/multimodal."""

    request_id: str = Field(default_factory=lambda: f"req_mm_{uuid.uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    human_trust_score: float = Field(..., ge=0.0, le=100.0, description="Overall Authentic Human Trust %")
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0, description="Overall Synthetic Deepfake Threat %")
    threat_level: ThreatLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    threat_indicators: list[str] = Field(default_factory=list)
    modality_weights: dict[str, float] = Field(default_factory=dict)
    voice_details: ModalityScoreBreakdown | None = None
    image_details: ModalityScoreBreakdown | None = None
    liveness_details: LivenessScoreBreakdown | None = None
    face_detected: bool | None = None
    anomaly_heatmap_grid: list[list[float]] | None = None
    processing_latency_ms: float

    @classmethod
    def from_trust_result(cls, result: TrustScoreResult, elapsed_ms: float) -> "MultiModalAnalysisResponse":
        """Factory creating response from internal TrustScoreResult."""
        voice_details = None
        if result.voice_prediction:
            voice_details = ModalityScoreBreakdown(
                synthetic_probability=result.voice_prediction.synthetic_probability,
                human_probability=result.voice_prediction.human_probability,
                classification=result.voice_prediction.classification,
                confidence=result.voice_prediction.confidence,
                latency_ms=result.voice_prediction.inference_latency_ms,
            )

        image_details = None
        face_detected = None
        heatmap = None
        if result.image_prediction:
            image_details = ModalityScoreBreakdown(
                synthetic_probability=result.image_prediction.synthetic_probability,
                human_probability=result.image_prediction.human_probability,
                classification=result.image_prediction.classification,
                confidence=result.image_prediction.confidence,
                latency_ms=result.image_prediction.inference_latency_ms,
            )
            face_detected = result.image_prediction.face_detected
            heatmap = result.image_prediction.anomaly_heatmap_grid

        liveness_details = None
        if result.liveness_result:
            liveness_details = LivenessScoreBreakdown(
                liveness_score=result.liveness_result.liveness_score,
                is_biologically_live=result.liveness_result.is_biologically_live,
                diagnostics=result.liveness_result.diagnostics,
                latency_ms=result.liveness_result.inference_latency_ms,
            )

        return cls(
            human_trust_score=result.human_trust_score,
            synthetic_threat_score=result.synthetic_threat_score,
            threat_level=result.threat_level,
            confidence=result.confidence,
            threat_indicators=result.threat_indicators,
            modality_weights=result.modality_weights,
            voice_details=voice_details,
            image_details=image_details,
            liveness_details=liveness_details,
            face_detected=face_detected,
            anomaly_heatmap_grid=heatmap,
            processing_latency_ms=round(elapsed_ms, 2),
        )


class ModelStatusResponse(BaseModel):
    """Response contract for GET /api/v1/models/status."""

    status: Literal["operational", "degraded", "offline"]
    device: str
    models_loaded: dict[str, dict[str, str | int | float]]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
