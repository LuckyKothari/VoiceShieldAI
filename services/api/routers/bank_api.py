"""Enterprise Banking Partner Fraud Prevention Routers."""

import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

from packages.core_ml.fusion.engine import MultiModalFusionEngine
from services.api.auth.api_keys import (
    APIKeyManager,
    APIKeyRecord,
    get_api_key_manager,
    verify_api_key,
)
from services.api.auth.rate_limiter import RateLimitResult, check_rate_limit_dependency
from services.api.config import AppSettings, get_settings
from services.api.dependencies import get_flagged_store, get_fusion_engine, get_threat_log_store
from services.api.schemas.bank import (
    BankCallerVerificationResponse,
    BankDecision,
    RegisterBankClientRequest,
    RegisterBankClientResponse,
)
from services.storage.flagged_store import FlaggedNumberStore
from services.storage.models import ThreatEvent
from services.storage.threat_store import ThreatLogStore

router = APIRouter(prefix="/api/v1/bank", tags=["Enterprise Banking Anti-Fraud API"])

ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/flac",
    "application/octet-stream",
}


@router.post(
    "/verify-transaction-caller",
    response_model=BankCallerVerificationResponse,
    status_code=status.HTTP_200_OK,
    summary="Real-Time Bank Transaction Voice Authorization",
    description=(
        "Evaluates caller voice against synthetic speech clones, cross-references the flagged scam database, "
        "and returns deterministic bank fraud action decisions (APPROVE, STEP_UP_AUTH, BLOCK)."
    ),
)
async def verify_transaction_caller(
    response: Response,
    caller_phone: Annotated[str, Form(description="Caller phone number (e.g. +12025550199)")],
    transaction_id: Annotated[str, Form(description="Bank transaction / wire transfer reference ID")],
    audio_file: Annotated[UploadFile, File(description="Voice call audio sample (WAV, MP3)")],
    transaction_amount: Annotated[float | None, Form(description="Optional transaction amount")] = None,
    auth_data: tuple[APIKeyRecord, RateLimitResult] = Depends(check_rate_limit_dependency),
    engine: MultiModalFusionEngine = Depends(get_fusion_engine),
    flagged_store: FlaggedNumberStore = Depends(get_flagged_store),
    threat_store: ThreatLogStore = Depends(get_threat_log_store),
    settings: AppSettings = Depends(get_settings),
) -> BankCallerVerificationResponse:
    """Enterprise caller voice authorization for high-risk banking transactions."""
    client_record, rate_info = auth_data
    _ = transaction_amount

    # Attach rate limiting telemetry headers
    response.headers["X-RateLimit-Limit"] = str(rate_info.limit)
    response.headers["X-RateLimit-Remaining"] = str(rate_info.remaining)
    response.headers["X-RateLimit-Reset"] = str(rate_info.reset_epoch)

    t0 = time.perf_counter()
    norm_phone = flagged_store.normalize_phone_number(caller_phone)

    # 1. Flagged Number Check
    flag_record = flagged_store.is_flagged(norm_phone)
    if flag_record is not None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Automatically block flagged spoof callers
        return BankCallerVerificationResponse(
            transaction_id=transaction_id,
            decision="BLOCK",
            reason=f"Caller phone number '{norm_phone}' is on the active deepfake scam blacklist: {flag_record.reason}",
            human_trust_score=0.0,
            synthetic_threat_score=100.0,
            threat_level="HIGH_RISK_SPOOF",
            is_caller_flagged=True,
            threat_indicators=["FLAGGED_SCAM_CALLER_BLACKLIST_MATCH"],
            recommended_action="Freeze transaction immediately and alert bank fraud operations.",
            processing_latency_ms=round(elapsed_ms, 2),
        )

    # 2. In-Memory Audio Extraction
    if audio_file.content_type and audio_file.content_type.lower() not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio type '{audio_file.content_type}'.",
        )

    audio_bytes = await audio_file.read()
    if len(audio_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio buffer is empty.")

    # 3. Offload ML Inference to Async Threadpool
    try:
        trust_result = await asyncio.wait_for(
            asyncio.to_thread(engine.analyze, audio_bytes=audio_bytes),
            timeout=settings.audio_inference_timeout_ms / 1000.0,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Bank voice verification exceeded latency budget.",
        ) from None
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Voice processing error: {e}",
        ) from e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Bank Decision Policy Matrix
    decision: BankDecision
    recommended_action: str
    reason: str

    if trust_result.threat_level == "HIGH_RISK_SPOOF" or trust_result.synthetic_threat_score >= 80.0:
        decision = "BLOCK"
        reason = f"High confidence synthetic voice clone detected ({trust_result.synthetic_threat_score}% Threat Score)."
        recommended_action = "Reject transaction immediately, lock online banking access, and flag caller phone number."
        # Auto-flag number on confirmed high risk clone
        flagged_store.flag_number(
            raw_phone=norm_phone,
            reason=f"Automated detection: Synthetic voice spoof during transaction {transaction_id}",
            threat_level="HIGH_RISK_SPOOF",
            reporter_id=client_record.client_id,
        )
    elif trust_result.threat_level in ("AI_GENERATED_THREAT", "SUSPICIOUS_LOW_CONFIDENCE") or trust_result.human_trust_score < 80.0:
        decision = "STEP_UP_AUTH"
        reason = f"Acoustic/liveness indicators show elevated risk (Human Trust {trust_result.human_trust_score}%)."
        recommended_action = "Require secondary out-of-band factor (SMS OTP, banking app push notification, or branch visit)."
    else:
        decision = "APPROVE"
        reason = f"Caller voice verified authentic (Human Trust {trust_result.human_trust_score}%)."
        recommended_action = "Proceed with standard transaction execution."

    # 5. Zero-Biometric Privacy Audit Log
    threat_store.log_event(
        ThreatEvent(
            event_id=f"bnk_tx_{transaction_id}",
            modality="audio",
            human_trust_score=trust_result.human_trust_score,
            synthetic_threat_score=trust_result.synthetic_threat_score,
            threat_level=trust_result.threat_level,
            confidence=trust_result.confidence,
            threat_indicators=trust_result.threat_indicators,
            phone_number_masked=norm_phone[:3] + "*****" + norm_phone[-4:] if len(norm_phone) >= 7 else norm_phone,
            processing_latency_ms=round(elapsed_ms, 2),
            client_id=client_record.client_id,
        )
    )

    return BankCallerVerificationResponse(
        transaction_id=transaction_id,
        decision=decision,
        reason=reason,
        human_trust_score=trust_result.human_trust_score,
        synthetic_threat_score=trust_result.synthetic_threat_score,
        threat_level=trust_result.threat_level,
        is_caller_flagged=False,
        threat_indicators=trust_result.threat_indicators,
        recommended_action=recommended_action,
        processing_latency_ms=round(elapsed_ms, 2),
    )


@router.post(
    "/register-client",
    response_model=RegisterBankClientResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Provision Bank Partner API Credentials",
    description="Provision a new cryptographic API key and rate limit quota for an enterprise financial partner.",
)
async def register_bank_client(
    payload: RegisterBankClientRequest,
    admin_record: APIKeyRecord = Depends(verify_api_key),
    key_manager: APIKeyManager = Depends(get_api_key_manager),
) -> RegisterBankClientResponse:
    """Register enterprise banking client."""
    if admin_record.role != "bank_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only administrators with 'bank_admin' role can provision client credentials.",
        )

    record = key_manager.register_client(
        client_name=payload.client_name,
        role=payload.role,
        rate_limit_per_minute=payload.rate_limit_per_minute,
    )

    return RegisterBankClientResponse(
        client_id=record.client_id,
        client_name=record.client_name,
        api_key=record.api_key,
        role=record.role,
        rate_limit_per_minute=record.rate_limit_per_minute,
        created_at=record.created_at,
    )
