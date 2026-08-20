"""Unit tests for VisualLivenessAnalyzer."""

import numpy as np

from packages.core_ml.liveness.visual_liveness import VisualLivenessAnalyzer


def generate_textured_face_crop(width: int = 224, height: int = 224, has_texture: bool = True) -> np.ndarray:
    """Simulate a face crop with natural micro-texture gradients vs completely flat synthetic image."""
    np.random.seed(42)
    # Base skin tone
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[:, :, 0] = 220  # R
    base[:, :, 1] = 180  # G
    base[:, :, 2] = 150  # B

    if has_texture:
        # Add natural micro-gradient noise simulating skin pores and capillaries
        noise = np.random.normal(0, 8, (height, width, 3)).astype(np.int16)
        textured = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Add specular highlights on eye/forehead regions
        textured[30:50, 90:130] = np.clip(textured[30:50, 90:130] + 50, 0, 255)
        res: np.ndarray = np.asarray(textured, dtype=np.uint8)
        return res
    else:
        # Flat over-smoothed surface
        return base


def test_visual_liveness_textured_face() -> None:
    """Verify visual liveness on textured face crop returns high liveness."""
    analyzer = VisualLivenessAnalyzer()
    face_img = generate_textured_face_crop(has_texture=True)

    report = analyzer.analyze(face_img)
    assert 0.0 <= report.skin_texture_entropy_score <= 1.0
    assert 0.0 <= report.specular_consistency_score <= 1.0
    assert 0.0 <= report.color_diversity_score <= 1.0
    assert 0.0 <= report.overall_visual_liveness <= 1.0
    assert report.overall_visual_liveness > 0.50


def test_visual_liveness_flat_image() -> None:
    """Verify flat plastic image receives lower texture score."""
    analyzer = VisualLivenessAnalyzer()
    flat_img = generate_textured_face_crop(has_texture=False)
    textured_img = generate_textured_face_crop(has_texture=True)

    flat_report = analyzer.analyze(flat_img)
    textured_report = analyzer.analyze(textured_img)

    assert textured_report.skin_texture_entropy_score >= flat_report.skin_texture_entropy_score


def test_empty_image_handling() -> None:
    """Verify empty image array returns 0.0 scores safely."""
    analyzer = VisualLivenessAnalyzer()
    empty_img = np.zeros((0, 0, 3), dtype=np.uint8)
    report = analyzer.analyze(empty_img)
    assert report.overall_visual_liveness == 0.0
