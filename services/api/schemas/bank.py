"""Data Schemas for Bank Partner Fraud Prevention & Client Provisioning."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from packages.core_ml.fusion.scoring import ThreatLevel

BankDecision = Literal["APPROVE", "STEP_UP_AUTH", "BLOCK"]


class BankCallerVerificationResponse(BaseModel):
    """Response contract for POST /api/v1/bank/verify-transaction-caller."""

    transaction_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    decision: BankDecision = Field(..., description="Actionable bank fraud engine decision: APPROVE, STEP_UP_AUTH, or BLOCK")
    reason: str
    human_trust_score: float = Field(..., ge=0.0, le=100.0)
    synthetic_threat_score: float = Field(..., ge=0.0, le=100.0)
    threat_level: ThreatLevel
    is_caller_flagged: bool = Field(..., description="Whether caller phone number is on the active spoofing blacklist")
    threat_indicators: list[str] = Field(default_factory=list)
    recommended_action: str
    processing_latency_ms: float


class RegisterBankClientRequest(BaseModel):
    """Payload to register and provision an enterprise banking partner."""

    client_name: str = Field(..., min_length=3, description="Official bank or enterprise organization name")
    role: str = Field(default="api_client", description="Assigned role: bank_admin, fraud_analyst, or api_client")
    rate_limit_per_minute: int = Field(default=300, ge=10, le=5000)


class RegisterBankClientResponse(BaseModel):
    """Response containing newly generated client credentials."""

    client_id: str
    client_name: str
    api_key: str = Field(..., description="Secret API key (only displayed once upon provisioning)")
    role: str
    rate_limit_per_minute: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
