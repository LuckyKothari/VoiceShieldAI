"""Configuration schema for Multi-Modal Fusion and Trust Scoring."""

from pydantic import BaseModel, Field


class FusionConfig(BaseModel):
    """Parameters governing dynamic reliability weighting, confidence scaling, and risk tiers."""

    # Base Modality Weights
    base_voice_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    base_image_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    base_liveness_weight: float = Field(default=0.25, ge=0.0, le=1.0)

    # Dynamic SNR & Quality Attenuation Thresholds
    nominal_snr_db: float = Field(default=18.0, description="SNR in dB above which audio reliability is 1.0")
    min_audio_duration_nominal_sec: float = Field(default=1.5, description="Duration above which length penalty is 1.0")
    non_face_weight_multiplier: float = Field(default=0.50, description="Multiplier for image weight when no face is found")

    # Threat Tier Decision Boundaries (Human Trust %)
    verified_human_threshold: float = Field(default=75.0, ge=0.0, le=100.0)
    suspicious_threshold: float = Field(default=45.0, ge=0.0, le=100.0)
    ai_threat_threshold: float = Field(default=15.0, ge=0.0, le=100.0)
