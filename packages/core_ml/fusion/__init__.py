"""Multi-Modal Fusion and Trust Scoring Package for VocalShield AI."""

from packages.core_ml.fusion.config import FusionConfig
from packages.core_ml.fusion.engine import MultiModalFusionEngine
from packages.core_ml.fusion.scoring import ThreatLevel, TrustScoreCalculator, TrustScoreResult

__all__ = [
    "FusionConfig",
    "ThreatLevel",
    "TrustScoreResult",
    "TrustScoreCalculator",
    "MultiModalFusionEngine",
]
