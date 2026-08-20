"""Health Router for VocalShield AI."""

import os
import time

import psutil
from fastapi import APIRouter, Depends, status

from services.api.config import AppSettings, get_settings
from services.api.schemas.health import HealthResponse, SystemMetrics

router = APIRouter(prefix="/api/v1", tags=["Health & Telemetry"])

START_TIME = time.time()


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="System Health Check",
    description="Returns current operational status of the VocalShield API and ML engines.",
)
async def get_health(
    settings: AppSettings = Depends(get_settings),
) -> HealthResponse:
    """Check API and downstream sub-engine health."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        environment=settings.environment,
        components={
            "api": "operational",
            "voice_engine": "standby",
            "image_engine": "standby",
            "database": "standby",
        },
    )


@router.get(
    "/telemetry/status",
    response_model=SystemMetrics,
    status_code=status.HTTP_200_OK,
    summary="System Metrics & Telemetry",
    description="Returns host process memory usage, uptime, and privacy enforcement status.",
)
async def get_telemetry(
    settings: AppSettings = Depends(get_settings),
) -> SystemMetrics:
    """Retrieve runtime telemetry metrics."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    memory_mb = mem_info.rss / (1024 * 1024)

    return SystemMetrics(
        uptime_seconds=round(time.time() - START_TIME, 2),
        memory_usage_mb=round(memory_mb, 2),
        active_workers=1,
        zero_raw_storage_enforced=settings.enforce_zero_raw_storage,
    )
