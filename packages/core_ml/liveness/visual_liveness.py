"""Visual Physiological Liveness Analyzer for Skin Micro-Texture & Specular Consistency."""

import cv2
import numpy as np
from pydantic import BaseModel, Field

from packages.core_ml.liveness.config import LivenessConfig


class VisualLivenessReport(BaseModel):
    """Diagnostic report on visual skin micro-texture, specular highlights, and dermis consistency."""

    skin_texture_entropy_score: float = Field(..., ge=0.0, le=1.0, description="Entropy score of facial micro-pores/fine lines")
    specular_consistency_score: float = Field(..., ge=0.0, le=1.0, description="Consistency of corneal and skin specular highlights")
    color_diversity_score: float = Field(..., ge=0.0, le=1.0, description="Micro-capillary chromatic variance score")
    overall_visual_liveness: float = Field(..., ge=0.0, le=1.0, description="Combined visual biological liveness score")


class VisualLivenessAnalyzer:
    """Extracts dermis micro-texture entropy and specular reflection physics from face crops."""

    def __init__(self, config: LivenessConfig | None = None) -> None:
        self.config = config or LivenessConfig()

    def analyze(self, face_rgb: np.ndarray) -> VisualLivenessReport:
        """Run visual liveness diagnostics on standardized face crop array (224, 224, 3).

        Args:
            face_rgb: Standardized face image crop uint8 [0, 255].

        Returns:
            VisualLivenessReport containing biological indicators.
        """
        if face_rgb.size == 0:
            return VisualLivenessReport(
                skin_texture_entropy_score=0.0,
                specular_consistency_score=0.0,
                color_diversity_score=0.0,
                overall_visual_liveness=0.0,
            )

        # 1. Skin Micro-Texture Gradient Entropy (Cheek / Forehead ROIs)
        texture_score = self._analyze_skin_texture_entropy(face_rgb)

        # 2. Specular Reflection Physics
        specular_score = self._analyze_specular_highlights(face_rgb)

        # 3. Micro-Capillary Chromatic Distribution
        color_score = self._analyze_chromatic_diversity(face_rgb)

        # 4. Weighted Combination
        overall = 0.45 * texture_score + 0.30 * specular_score + 0.25 * color_score
        overall_clamped = float(np.clip(overall, 0.0, 1.0))

        return VisualLivenessReport(
            skin_texture_entropy_score=round(texture_score, 4),
            specular_consistency_score=round(specular_score, 4),
            color_diversity_score=round(color_score, 4),
            overall_visual_liveness=round(overall_clamped, 4),
        )

    def _analyze_skin_texture_entropy(self, face_rgb: np.ndarray) -> float:
        """Calculate discrete Shannon entropy of spatial gradient magnitudes across dermis ROIs."""
        h, w, _ = face_rgb.shape
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)

        # Extract cheek and forehead patches
        forehead = gray[int(h * 0.10) : int(h * 0.35), int(w * 0.25) : int(w * 0.75)]
        left_cheek = gray[int(h * 0.45) : int(h * 0.75), int(w * 0.15) : int(w * 0.45)]
        right_cheek = gray[int(h * 0.45) : int(h * 0.75), int(w * 0.55) : int(w * 0.85)]

        patches = [p for p in [forehead, left_cheek, right_cheek] if p.size > 0]
        if not patches:
            return 0.5

        entropies: list[float] = []
        for patch in patches:
            # Sobel spatial gradients
            grad_x = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
            magnitude = np.sqrt(grad_x**2.0 + grad_y**2.0)

            # Discrete probability distribution (32 bins over [0, 255])
            counts, _ = np.histogram(magnitude, bins=32, range=(0, 255))
            total_counts = np.sum(counts)
            if total_counts > 0:
                p = counts / total_counts
                p = p[p > 0]
                # Discrete Shannon Entropy: H in [0.0, log2(32) = 5.0 bits]
                shannon_h = float(-np.sum(p * np.log2(p)))
            else:
                shannon_h = 0.0
            entropies.append(shannon_h)

        avg_entropy = float(np.mean(entropies))

        # Normalized score: Real textured dermis has Shannon entropy ~ 1.5 - 4.5 bits (out of 5.0)
        # Perfectly flat / blurred plastic surfaces have entropy < 0.5 bits
        if avg_entropy >= 1.5:
            score = 0.70 + 0.30 * min((avg_entropy - 1.5) / 2.5, 1.0)
        else:
            score = 0.70 * (avg_entropy / 1.5)

        return float(np.clip(score, 0.0, 1.0))

    def _analyze_specular_highlights(self, face_rgb: np.ndarray) -> float:
        """Measure natural optical specular highlight distribution on eyes and facial contours."""
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
        p98 = np.percentile(gray, self.config.specular_highlight_percentile)
        p50 = np.percentile(gray, 50)

        contrast_ratio = float((p98 - p50) / (p50 + 1e-6))

        # Natural facial illumination specular dynamic range
        if 0.15 <= contrast_ratio <= 2.5:
            score = 0.80
        else:
            score = max(0.2, 1.0 - abs(contrast_ratio - 0.8) * 0.5)

        return float(np.clip(score, 0.0, 1.0))

    def _analyze_chromatic_diversity(self, face_rgb: np.ndarray) -> float:
        """Measure natural hemoglobin chromatic variation in Lab color space."""
        lab = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2LAB)
        # a* channel (green-red axis / capillary blood perfusion)
        a_channel = lab[:, :, 1].astype(np.float32)

        a_std = float(np.std(a_channel))
        # Natural face skin capillary variation std ~ 2.0 - 15.0
        if a_std >= 2.0:
            score = 0.75 + 0.25 * min((a_std - 2.0) / 8.0, 1.0)
        else:
            score = 0.75 * (a_std / 2.0)

        return float(np.clip(score, 0.0, 1.0))
