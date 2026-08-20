"""Health and Telemetry Schemas."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class ComponentStatus(BaseModel):
    """Status details for an individual system component."""

    status: Literal["operational", "degraded", "offline", "standby"] = "operational"
    latency_ms: float | None = None
    message: str | None = None


class HealthResponse(BaseModel):
    """API Health Check Response contract."""

    status: Literal["healthy", "degraded", "unhealthy"] = "healthy"
    version: str = Field(..., description="Semantic version of VocalShield AI API")
    environment: str = Field(..., description="Deployment environment (development, staging, production)")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    components: dict[str, str] = Field(
        default_factory=lambda: {
            "api": "operational",
            "voice_engine": "standby",
            "image_engine": "standby",
            "database": "standby",
        }
    )


class SystemMetrics(BaseModel):
    """Runtime system performance and resource metrics."""

    uptime_seconds: float
    memory_usage_mb: float
    active_workers: int
    zero_raw_storage_enforced: bool = True
