"""SecOps & Privacy-Preserving Threat Intelligence Routers."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from packages.core_ml.fusion.scoring import ThreatLevel
from services.api.dependencies import get_flagged_store, get_threat_log_store
from services.api.schemas.threats import (
    CheckNumberResponse,
    FlaggedNumbersResponse,
    FlagNumberRequest,
    ThreatEventsResponse,
)
from services.storage.flagged_store import FlaggedNumberStore
from services.storage.models import FlaggedNumberRecord, ModalityType, ThreatStatistics
from services.storage.threat_store import ThreatLogStore

router = APIRouter(prefix="/api/v1/threats", tags=["Threat Intelligence & Audit Logging"])


@router.get(
    "/events",
    response_model=ThreatEventsResponse,
    status_code=status.HTTP_200_OK,
    summary="Query Threat Audit Logs",
    description="Retrieve paginated, privacy-preserving detection telemetry records with optional threat level and modality filters.",
)
async def get_threat_events(
    threat_level: Annotated[ThreatLevel | None, Query(description="Filter by threat level tier")] = None,
    modality: Annotated[ModalityType | None, Query(description="Filter by modality (audio, image, multimodal)")] = None,
    min_synthetic_score: Annotated[float | None, Query(ge=0.0, le=100.0, description="Minimum synthetic threat score")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    store: ThreatLogStore = Depends(get_threat_log_store),
) -> ThreatEventsResponse:
    """Retrieve filtered audit events."""
    events, total = store.query_events(
        threat_level=threat_level,
        modality=modality,
        min_synthetic_score=min_synthetic_score,
        limit=limit,
        offset=offset,
    )
    return ThreatEventsResponse(
        total_count=total,
        limit=limit,
        offset=offset,
        events=events,
    )


@router.get(
    "/stats",
    response_model=ThreatStatistics,
    status_code=status.HTTP_200_OK,
    summary="SecOps Intelligence Analytics",
    description="Retrieve real-time telemetry metrics: deepfake detection rate, total scans, p95 latency, and threat breakdown.",
)
async def get_threat_stats(
    store: ThreatLogStore = Depends(get_threat_log_store),
) -> ThreatStatistics:
    """Retrieve aggregated threat statistics."""
    return store.get_statistics()


@router.get(
    "/flagged",
    response_model=FlaggedNumbersResponse,
    status_code=status.HTTP_200_OK,
    summary="List Flagged Scam Numbers",
    description="Retrieve paginated list of numbers flagged for synthetic vishing and audio deepfake scams.",
)
async def list_flagged_numbers(
    threat_level: Annotated[ThreatLevel | None, Query(description="Filter by threat level tier")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    store: FlaggedNumberStore = Depends(get_flagged_store),
) -> FlaggedNumbersResponse:
    """List flagged caller phone numbers."""
    records, total = store.list_flagged(threat_level=threat_level, limit=limit, offset=offset)
    return FlaggedNumbersResponse(
        total_count=total,
        limit=limit,
        offset=offset,
        flagged_numbers=records,
    )


@router.post(
    "/flagged",
    response_model=FlaggedNumberRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Flag Deepfake Scam Number",
    description="Add or update a suspicious phone number involved in synthetic spoofing.",
)
async def flag_number(
    payload: FlagNumberRequest,
    store: FlaggedNumberStore = Depends(get_flagged_store),
) -> FlaggedNumberRecord:
    """Flag a phone number."""
    return store.flag_number(
        raw_phone=payload.phone_number,
        reason=payload.reason,
        threat_level=payload.threat_level,
        reporter_id=payload.reporter_id,
    )


@router.get(
    "/flagged/{phone_number}",
    response_model=CheckNumberResponse,
    status_code=status.HTTP_200_OK,
    summary="Check Phone Number Flagged Status",
    description="Check if a specific phone number is flagged as an active vishing or voice spoof threat.",
)
async def check_number_status(
    phone_number: str,
    store: FlaggedNumberStore = Depends(get_flagged_store),
) -> CheckNumberResponse:
    """Check single phone number status."""
    norm_phone = store.normalize_phone_number(phone_number)
    record = store.is_flagged(norm_phone)
    return CheckNumberResponse(
        phone_number=norm_phone,
        is_flagged=record is not None,
        record=record,
    )


@router.delete(
    "/flagged/{phone_number}",
    status_code=status.HTTP_200_OK,
    summary="Unflag / Remove Phone Number",
    description="Remove a phone number from the active flagged database.",
)
async def unflag_number(
    phone_number: str,
    store: FlaggedNumberStore = Depends(get_flagged_store),
) -> dict[str, str | bool]:
    """Unflag a phone number."""
    norm_phone = store.normalize_phone_number(phone_number)
    removed = store.unflag_number(norm_phone)
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Phone number '{norm_phone}' not found in flagged store.",
        )
    return {"success": True, "message": f"Phone number '{norm_phone}' successfully unflagged."}
