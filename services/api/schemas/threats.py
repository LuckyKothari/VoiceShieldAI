"""Request and Response Schemas for Threat Auditing & Flagged Caller APIs."""

from pydantic import BaseModel, Field

from packages.core_ml.fusion.scoring import ThreatLevel
from services.storage.models import FlaggedNumberRecord, ThreatEvent


class ThreatEventsResponse(BaseModel):
    """Paginated list of threat audit log events."""

    total_count: int
    limit: int
    offset: int
    events: list[ThreatEvent]


class FlagNumberRequest(BaseModel):
    """Payload to flag a suspicious / deepfake phone number."""

    phone_number: str = Field(..., description="Phone number to flag (e.g. +12025550199)")
    reason: str = Field(..., min_length=3, description="Incident description or attack details")
    threat_level: ThreatLevel = Field(default="HIGH_RISK_SPOOF")
    reporter_id: str = Field(default="security_analyst")


class FlaggedNumbersResponse(BaseModel):
    """Paginated list of flagged phone numbers."""

    total_count: int
    limit: int
    offset: int
    flagged_numbers: list[FlaggedNumberRecord]


class CheckNumberResponse(BaseModel):
    """Status check on whether a phone number is flagged."""

    phone_number: str
    is_flagged: bool
    record: FlaggedNumberRecord | None = None
