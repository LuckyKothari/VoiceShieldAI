"""Configuration schema for Physiological Liveness Detection."""

from pydantic import BaseModel, Field


class LivenessConfig(BaseModel):
    """Configuration parameters for acoustic and visual biological liveness assessment."""

    # Acoustic Respiration & Pause Settings
    breath_band_low_hz: float = Field(default=1500.0, description="Lower cutoff for inhalation noise analysis")
    breath_band_high_hz: float = Field(default=4500.0, description="Upper cutoff for inhalation noise analysis")
    pause_energy_threshold_db: float = Field(default=-38.0, description="Energy threshold below which frames are pauses")
    min_pause_duration_ms: float = Field(default=80.0, description="Minimum duration to be counted as an authentic pause")
    max_pause_duration_ms: float = Field(default=1200.0, description="Maximum natural utterance pause duration")

    # Visual Micro-Texture Settings
    texture_patch_size: int = Field(default=32, description="ROI patch size for skin texture entropy calculation")
    specular_highlight_percentile: float = Field(default=98.0, description="Percentile threshold for specular reflections")

    # Fusion Weights
    audio_liveness_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    visual_liveness_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    liveness_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
