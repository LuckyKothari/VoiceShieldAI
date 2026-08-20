"""Unified Multi-Modal Physiological Liveness Engine for VocalShield AI."""

import time

import numpy as np
from pydantic import BaseModel, Field

from packages.core_ml.audio.preprocessor import AudioPreprocessor
from packages.core_ml.liveness.audio_liveness import AcousticLivenessAnalyzer, AudioLivenessReport
from packages.core_ml.liveness.config import LivenessConfig
from packages.core_ml.liveness.visual_liveness import VisualLivenessAnalyzer, VisualLivenessReport
from packages.core_ml.vision.preprocessor import VisionPreprocessor


class LivenessResult(BaseModel):
    """Calibrated biological liveness evaluation result."""

    liveness_score: float = Field(..., ge=0.0, le=1.0, description="Overall biological liveness probability score")
    is_biologically_live: bool = Field(..., description="Whether input meets the biological liveness threshold")
    audio_report: AudioLivenessReport | None = None
    visual_report: VisualLivenessReport | None = None
    diagnostics: dict[str, float] = Field(default_factory=dict)
    inference_latency_ms: float = Field(..., description="Liveness computation latency in milliseconds")


class PhysiologicalLivenessEngine:
    """Unified engine coordinating acoustic breath dynamics and visual dermis micro-texture analysis."""

    def __init__(
        self,
        config: LivenessConfig | None = None,
        audio_preprocessor: AudioPreprocessor | None = None,
        vision_preprocessor: VisionPreprocessor | None = None,
    ) -> None:
        self.config = config or LivenessConfig()
        self.audio_analyzer = AcousticLivenessAnalyzer(self.config)
        self.visual_analyzer = VisualLivenessAnalyzer(self.config)
        self.audio_preprocessor = audio_preprocessor or AudioPreprocessor()
        self.vision_preprocessor = vision_preprocessor or VisionPreprocessor()

    def assess_audio_bytes(self, audio_bytes: bytes) -> AudioLivenessReport:
        """Process in-memory audio bytes and return acoustic liveness report."""
        chunks, _ = self.audio_preprocessor.preprocess(audio_bytes)
        if not chunks:
            return self.audio_analyzer.analyze(np.array([], dtype=np.float32))

        # Concatenate chunks for complete temporal pause/breath analysis
        full_audio = np.concatenate(chunks)
        return self.audio_analyzer.analyze(full_audio, sample_rate=self.audio_preprocessor.config.target_sample_rate)

    def assess_image_bytes(self, image_bytes: bytes) -> VisualLivenessReport:
        """Process in-memory image bytes and return visual dermis liveness report."""
        crop_result = self.vision_preprocessor.preprocess(image_bytes)
        return self.visual_analyzer.analyze(crop_result.face_rgb)

    def assess_multimodal(
        self,
        audio_bytes: bytes | None = None,
        image_bytes: bytes | None = None,
    ) -> LivenessResult:
        """Evaluate biological liveness across available audio and/or visual modalities."""
        if audio_bytes is None and image_bytes is None:
            raise ValueError("At least one modality (audio_bytes or image_bytes) must be provided.")

        t0 = time.perf_counter()
        audio_report: AudioLivenessReport | None = None
        visual_report: VisualLivenessReport | None = None
        diagnostics: dict[str, float] = {}

        if audio_bytes is not None:
            audio_report = self.assess_audio_bytes(audio_bytes)
            diagnostics["breath_cadence"] = audio_report.breath_cadence_score
            diagnostics["pause_entropy"] = audio_report.pause_entropy_score
            diagnostics["vocal_perturbation"] = audio_report.vocal_perturbation_score

        if image_bytes is not None:
            visual_report = self.assess_image_bytes(image_bytes)
            diagnostics["skin_texture_entropy"] = visual_report.skin_texture_entropy_score
            diagnostics["specular_consistency"] = visual_report.specular_consistency_score
            diagnostics["color_diversity"] = visual_report.color_diversity_score

        # Multi-modal fusion
        if audio_report is not None and visual_report is not None:
            total_weight = self.config.audio_liveness_weight + self.config.visual_liveness_weight
            combined_score = (
                self.config.audio_liveness_weight * audio_report.overall_audio_liveness
                + self.config.visual_liveness_weight * visual_report.overall_visual_liveness
            ) / max(total_weight, 1e-6)
        elif audio_report is not None:
            combined_score = audio_report.overall_audio_liveness
        elif visual_report is not None:
            combined_score = visual_report.overall_visual_liveness
        else:
            combined_score = 0.0

        combined_score = round(max(0.0, min(1.0, float(combined_score))), 4)
        is_live = bool(combined_score >= self.config.liveness_threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return LivenessResult(
            liveness_score=combined_score,
            is_biologically_live=is_live,
            audio_report=audio_report,
            visual_report=visual_report,
            diagnostics=diagnostics,
            inference_latency_ms=round(elapsed_ms, 2),
        )
