"""Data Models for Zero-Persistence Threat Log & Flagged Number Store."""

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from packages.core_ml.fusion.scoring import ThreatLevel

ModalityType = Literal["audio", "image", "multimodal"]


class ThreatEvent(BaseModel):
    """Immutable audit record of an anti-spoofing / deepfake detection event."""

    event_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:14]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    modality: ModalityType
    human_trust_score: float = Field(..., ge=0.0, le=100.0)
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0)
    threat_level: ThreatLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    threat_indicators: list[str] = Field(default_factory=list)
    caller_hash: str | None = None
    phone_number_masked: str | None = None
    processing_latency_ms: float
    client_id: str | None = None


class FlaggedNumberRecord(BaseModel):
    """Entry representing a known synthetic spoof / scam phone number."""

    phone_number: str = Field(..., description="E.164 normalized phone number (e.g. +12025550199)")
    threat_level: ThreatLevel = "HIGH_RISK_SPOOF"
    reason: str = Field(..., description="Details regarding the deepfake vishing / scam incident")
    flagged_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reporter_id: str = Field(default="system_detection", description="Identifier of the reporting entity or model")
    incident_count: int = Field(default=1, ge=1)
    is_active: bool = True


class ThreatStatistics(BaseModel):
    """Aggregated SecOps threat intelligence statistics."""

    total_scans: int
    deepfakes_detected: int
    deepfake_detection_rate_pct: float
    verified_human_scans: int
    high_risk_spoofs_blocked: int
    avg_human_trust_score: float
    p95_processing_latency_ms: float
    threat_level_distribution: dict[str, int]
    top_threat_indicators: dict[str, int]
