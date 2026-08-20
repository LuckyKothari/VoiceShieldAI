"""High-Level Multi-Modal Fusion Engine for End-to-End Deepfake Detection."""

import time

from packages.core_ml.audio.classifier import VoicePrediction, VoiceSpoofClassifier
from packages.core_ml.fusion.config import FusionConfig
from packages.core_ml.fusion.scoring import TrustScoreCalculator, TrustScoreResult
from packages.core_ml.liveness.engine import LivenessResult, PhysiologicalLivenessEngine
from packages.core_ml.vision.classifier import ImageDeepfakeClassifier, ImagePrediction


class MultiModalFusionEngine:
    """Unified engine coordinating voice anti-spoofing, visual deepfakes, and physiological liveness."""

    def __init__(
        self,
        config: FusionConfig | None = None,
        voice_classifier: VoiceSpoofClassifier | None = None,
        image_classifier: ImageDeepfakeClassifier | None = None,
        liveness_engine: PhysiologicalLivenessEngine | None = None,
    ) -> None:
        self.config = config or FusionConfig()
        self.voice_classifier = voice_classifier or VoiceSpoofClassifier()
        self.image_classifier = image_classifier or ImageDeepfakeClassifier()
        self.liveness_engine = liveness_engine or PhysiologicalLivenessEngine()
        self.calculator = TrustScoreCalculator(self.config)

    def analyze(
        self,
        audio_bytes: bytes | None = None,
        image_bytes: bytes | None = None,
    ) -> TrustScoreResult:
        """Run full multimodal in-memory deepfake detection and return calibrated Trust Scores.

        Args:
            audio_bytes: Raw audio byte buffer (WAV, MP3, PCM) or None.
            image_bytes: Raw image byte buffer (JPEG, PNG, WebP) or None.

        Returns:
            TrustScoreResult containing Human % vs. Synthetic %, Threat Level, and diagnostic breakdowns.
        """
        if audio_bytes is None and image_bytes is None:
            raise ValueError("At least one input modality (audio_bytes or image_bytes) must be provided.")

        t0 = time.perf_counter()

        voice_pred: VoicePrediction | None = None
        image_pred: ImagePrediction | None = None

        # 1. Voice Classification
        if audio_bytes is not None:
            voice_pred = self.voice_classifier.predict(audio_bytes)

        # 2. Image Deepfake Classification
        if image_bytes is not None:
            image_pred = self.image_classifier.predict(image_bytes)

        # 3. Physiological Liveness Assessment
        liveness_res: LivenessResult | None = self.liveness_engine.assess_multimodal(
            audio_bytes=audio_bytes,
            image_bytes=image_bytes,
        )

        # 4. Multi-Modal Fusion & Calibrated Trust Scoring
        result = self.calculator.calculate(
            voice_pred=voice_pred,
            image_pred=image_pred,
            liveness_res=liveness_res,
        )

        # Record total pipeline latency
        total_latency = (time.perf_counter() - t0) * 1000.0
        result.fusion_latency_ms = round(total_latency, 2)

        return result
