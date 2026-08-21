from functools import lru_cache

try:
    import torch
except (ImportError, OSError):
    torch = None

from packages.core_ml.audio.classifier import VoiceSpoofClassifier
from packages.core_ml.fusion.config import FusionConfig
from packages.core_ml.fusion.engine import MultiModalFusionEngine
from packages.core_ml.liveness.config import LivenessConfig
from packages.core_ml.liveness.engine import PhysiologicalLivenessEngine
from packages.core_ml.vision.classifier import ImageDeepfakeClassifier
from services.api.config import get_settings
from services.storage.flagged_store import FlaggedNumberStore
from services.storage.threat_store import ThreatLogStore


@lru_cache
def get_voice_classifier() -> VoiceSpoofClassifier:
    """Provide cached singleton instance of VoiceSpoofClassifier."""
    settings = get_settings()
    has_cuda = torch is not None and torch.cuda.is_available()
    device = "cuda" if settings.model_device == "cuda" and has_cuda else "cpu"
    return VoiceSpoofClassifier(device=device)


@lru_cache
def get_image_classifier() -> ImageDeepfakeClassifier:
    """Provide cached singleton instance of ImageDeepfakeClassifier."""
    settings = get_settings()
    has_cuda = torch is not None and torch.cuda.is_available()
    device = "cuda" if settings.model_device == "cuda" and has_cuda else "cpu"
    return ImageDeepfakeClassifier(device=device)


@lru_cache
def get_liveness_engine() -> PhysiologicalLivenessEngine:
    """Provide cached singleton instance of PhysiologicalLivenessEngine."""
    config = LivenessConfig()
    return PhysiologicalLivenessEngine(config=config)


@lru_cache
def get_fusion_engine() -> MultiModalFusionEngine:
    """Provide cached singleton instance of MultiModalFusionEngine."""
    settings = get_settings()
    fusion_config = FusionConfig(
        base_voice_weight=settings.audio_weight,
        base_image_weight=settings.image_weight,
        base_liveness_weight=settings.liveness_weight,
    )
    return MultiModalFusionEngine(
        config=fusion_config,
        voice_classifier=get_voice_classifier(),
        image_classifier=get_image_classifier(),
        liveness_engine=get_liveness_engine(),
    )


@lru_cache
def get_threat_log_store() -> ThreatLogStore:
    """Provide cached singleton instance of ThreatLogStore."""
    return ThreatLogStore()


@lru_cache
def get_flagged_store() -> FlaggedNumberStore:
    """Provide cached singleton instance of FlaggedNumberStore."""
    return FlaggedNumberStore()
