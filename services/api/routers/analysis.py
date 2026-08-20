"""Inference Routers for Audio, Visual, and Multi-Modal Trust Scoring."""

import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from packages.core_ml.fusion.engine import MultiModalFusionEngine
from services.api.config import AppSettings, get_settings
from services.api.dependencies import (
    get_fusion_engine,
    get_image_classifier,
    get_liveness_engine,
    get_threat_log_store,
    get_voice_classifier,
)
from services.api.schemas.analysis import (
    AudioAnalysisResponse,
    ImageAnalysisResponse,
    LivenessScoreBreakdown,
    ModalityScoreBreakdown,
    ModelStatusResponse,
    MultiModalAnalysisResponse,
)
from services.storage.models import ThreatEvent
from services.storage.threat_store import ThreatLogStore

router = APIRouter(prefix="/api/v1", tags=["Real-Time Inference & Trust Scoring"])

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

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}


@router.post(
    "/analyze/audio",
    response_model=AudioAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Audio Anti-Spoofing & Voice Clone Analysis",
    description="Analyzes an uploaded audio stream in-memory, computing Human vs Synthetic Trust Scores and respiration dynamics.",
)
async def analyze_audio(
    audio_file: Annotated[UploadFile, File(description="Audio file buffer (WAV, MP3, PCM)")],
    engine: MultiModalFusionEngine = Depends(get_fusion_engine),
    settings: AppSettings = Depends(get_settings),
    threat_store: ThreatLogStore = Depends(get_threat_log_store),
) -> AudioAnalysisResponse:
    """Analyze in-memory audio byte stream."""
    if audio_file.content_type and audio_file.content_type.lower() not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio media type '{audio_file.content_type}'. Supported: WAV, MP3, OGG, FLAC.",
        )

    t0 = time.perf_counter()
    audio_bytes = await audio_file.read()

    if len(audio_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file buffer is empty.")

    try:
        # Offload CPU-intensive feature extraction & inference to async worker threadpool
        trust_result = await asyncio.wait_for(
            asyncio.to_thread(engine.analyze, audio_bytes=audio_bytes),
            timeout=settings.audio_inference_timeout_ms / 1000.0,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Audio inference exceeded latency budget of {settings.audio_inference_timeout_ms}ms.",
        ) from None
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Audio processing error: {e}",
        ) from e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    voice_pred = trust_result.voice_prediction
    if not voice_pred:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Voice prediction failed.")

    liveness_details = None
    if trust_result.liveness_result:
        liveness_details = LivenessScoreBreakdown(
            liveness_score=trust_result.liveness_result.liveness_score,
            is_biologically_live=trust_result.liveness_result.is_biologically_live,
            diagnostics=trust_result.liveness_result.diagnostics,
            latency_ms=trust_result.liveness_result.inference_latency_ms,
        )

    response = AudioAnalysisResponse(
        human_trust_score=trust_result.human_trust_score,
        synthetic_threat_score=trust_result.synthetic_threat_score,
        threat_level=trust_result.threat_level,
        confidence=trust_result.confidence,
        threat_indicators=trust_result.threat_indicators,
        voice_details=ModalityScoreBreakdown(
            synthetic_probability=voice_pred.synthetic_probability,
            human_probability=voice_pred.human_probability,
            classification=voice_pred.classification,
            confidence=voice_pred.confidence,
            latency_ms=voice_pred.inference_latency_ms,
        ),
        liveness_details=liveness_details,
        processing_latency_ms=round(elapsed_ms, 2),
    )

    # Privacy-Preserving Audit Logging (Zero Biometrics Stored)
    threat_store.log_event(
        ThreatEvent(
            event_id=response.request_id,
            timestamp=response.timestamp,
            modality="audio",
            human_trust_score=response.human_trust_score,
            synthetic_threat_score=response.synthetic_threat_score,
            threat_level=response.threat_level,
            confidence=response.confidence,
            threat_indicators=response.threat_indicators,
            processing_latency_ms=response.processing_latency_ms,
        )
    )

    return response


@router.post(
    "/analyze/image",
    response_model=ImageAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Visual Deepfake & Facial Forgery Analysis",
    description="Analyzes an uploaded face image in-memory, extracting 7x7 spatial anomaly activation maps and dermis texture liveness.",
)
async def analyze_image(
    image_file: Annotated[UploadFile, File(description="Image file buffer (JPEG, PNG, WebP)")],
    engine: MultiModalFusionEngine = Depends(get_fusion_engine),
    settings: AppSettings = Depends(get_settings),
    threat_store: ThreatLogStore = Depends(get_threat_log_store),
) -> ImageAnalysisResponse:
    """Analyze in-memory image byte stream."""
    if image_file.content_type and image_file.content_type.lower() not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image media type '{image_file.content_type}'. Supported: JPEG, PNG, WebP.",
        )

    t0 = time.perf_counter()
    image_bytes = await image_file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image file buffer is empty.")

    try:
        trust_result = await asyncio.wait_for(
            asyncio.to_thread(engine.analyze, image_bytes=image_bytes),
            timeout=settings.image_inference_timeout_ms / 1000.0,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Image inference exceeded latency budget of {settings.image_inference_timeout_ms}ms.",
        ) from None
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image processing error: {e}",
        ) from e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    image_pred = trust_result.image_prediction
    if not image_pred:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Image prediction failed.")

    liveness_details = None
    if trust_result.liveness_result:
        liveness_details = LivenessScoreBreakdown(
            liveness_score=trust_result.liveness_result.liveness_score,
            is_biologically_live=trust_result.liveness_result.is_biologically_live,
            diagnostics=trust_result.liveness_result.diagnostics,
            latency_ms=trust_result.liveness_result.inference_latency_ms,
        )

    response = ImageAnalysisResponse(
        human_trust_score=trust_result.human_trust_score,
        synthetic_threat_score=trust_result.synthetic_threat_score,
        threat_level=trust_result.threat_level,
        confidence=trust_result.confidence,
        face_detected=image_pred.face_detected,
        bounding_box=image_pred.bounding_box,
        anomaly_heatmap_grid=image_pred.anomaly_heatmap_grid,
        threat_indicators=trust_result.threat_indicators,
        image_details=ModalityScoreBreakdown(
            synthetic_probability=image_pred.synthetic_probability,
            human_probability=image_pred.human_probability,
            classification=image_pred.classification,
            confidence=image_pred.confidence,
            latency_ms=image_pred.inference_latency_ms,
        ),
        liveness_details=liveness_details,
        processing_latency_ms=round(elapsed_ms, 2),
    )

    # Privacy-Preserving Audit Logging
    threat_store.log_event(
        ThreatEvent(
            event_id=response.request_id,
            timestamp=response.timestamp,
            modality="image",
            human_trust_score=response.human_trust_score,
            synthetic_threat_score=response.synthetic_threat_score,
            threat_level=response.threat_level,
            confidence=response.confidence,
            threat_indicators=response.threat_indicators,
            processing_latency_ms=response.processing_latency_ms,
        )
    )

    return response


@router.post(
    "/analyze/multimodal",
    response_model=MultiModalAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-Modal Joint Trust Scoring",
    description="Fuses joint audio and visual byte streams in-memory into a unified Human % vs. Synthetic % Trust Score.",
)
async def analyze_multimodal(
    audio_file: Annotated[UploadFile | None, File(description="Optional Audio file buffer")] = None,
    image_file: Annotated[UploadFile | None, File(description="Optional Image file buffer")] = None,
    engine: MultiModalFusionEngine = Depends(get_fusion_engine),
    settings: AppSettings = Depends(get_settings),
    threat_store: ThreatLogStore = Depends(get_threat_log_store),
) -> MultiModalAnalysisResponse:
    """Analyze joint audio and visual stream in-memory."""
    if audio_file is None and image_file is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one modality (audio_file or image_file) must be uploaded for analysis.",
        )

    t0 = time.perf_counter()

    audio_bytes = await audio_file.read() if audio_file else None
    image_bytes = await image_file.read() if image_file else None

    try:
        trust_result = await asyncio.wait_for(
            asyncio.to_thread(engine.analyze, audio_bytes=audio_bytes, image_bytes=image_bytes),
            timeout=settings.multimodal_inference_timeout_ms / 1000.0,
        )
    except TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Multi-modal inference exceeded latency budget of {settings.multimodal_inference_timeout_ms}ms.",
        ) from None
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Multi-modal processing error: {e}",
        ) from e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response = MultiModalAnalysisResponse.from_trust_result(trust_result, elapsed_ms)

    # Privacy-Preserving Audit Logging
    threat_store.log_event(
        ThreatEvent(
            event_id=response.request_id,
            timestamp=response.timestamp,
            modality="multimodal",
            human_trust_score=response.human_trust_score,
            synthetic_threat_score=response.synthetic_threat_score,
            threat_level=response.threat_level,
            confidence=response.confidence,
            threat_indicators=response.threat_indicators,
            processing_latency_ms=response.processing_latency_ms,
        )
    )

    return response


@router.get(
    "/models/status",
    response_model=ModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="ML Inference Models Operational Status",
    description="Returns metadata, active device placement, and health of loaded neural models.",
)
async def get_models_status() -> ModelStatusResponse:
    """Retrieve operational status of all neural classifiers."""
    voice_clf = get_voice_classifier()
    image_clf = get_image_classifier()
    _ = get_liveness_engine()

    voice_params = sum(p.numel() for p in voice_clf.model.parameters())
    image_params = sum(p.numel() for p in image_clf.model.parameters())

    return ModelStatusResponse(
        status="operational",
        device=str(voice_clf.device),
        models_loaded={
            "voice_spectrogram_cnn": {
                "architecture": "DualBranchSpectrogramCNN",
                "parameters": voice_params,
                "device": str(voice_clf.device),
                "status": "ready",
            },
            "visual_deepfake_cnn": {
                "architecture": "VisualDeepfakeCNN (Xception)",
                "parameters": image_params,
                "device": str(image_clf.device),
                "status": "ready",
            },
            "physiological_liveness_engine": {
                "modalities": "Acoustic Respiration & Dermis Micro-Texture",
                "status": "ready",
            },
        },
    )
