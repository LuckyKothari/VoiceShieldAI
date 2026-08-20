"""Unit tests for TrustScoreCalculator and mathematical fusion logic."""

import pytest

from packages.core_ml.audio.classifier import VoicePrediction
from packages.core_ml.audio.config import AudioMetadata
from packages.core_ml.fusion.config import FusionConfig
from packages.core_ml.fusion.scoring import TrustScoreCalculator
from packages.core_ml.liveness.engine import LivenessResult
from packages.core_ml.vision.classifier import ImagePrediction


def create_mock_voice_prediction(synthetic_prob: float = 0.1, snr_db: float = 20.0) -> VoicePrediction:
    """Helper to create a mock VoicePrediction."""
    return VoicePrediction(
        synthetic_probability=synthetic_prob,
        human_probability=1.0 - synthetic_prob,
        classification="AUTHENTIC" if synthetic_prob < 0.3 else "SYNTHETIC_CLONE",
        confidence=0.95,
        inference_latency_ms=12.0,
        chunk_scores=[synthetic_prob],
        metadata=AudioMetadata(
            original_sample_rate=16000,
            duration_seconds=3.0,
            channels=1,
            num_chunks=1,
            rms_energy_db=-18.0,
            estimated_snr_db=snr_db,
            is_silent=False,
        ),
    )


def create_mock_image_prediction(synthetic_prob: float = 0.1, face_detected: bool = True) -> ImagePrediction:
    """Helper to create a mock ImagePrediction."""
    return ImagePrediction(
        synthetic_probability=synthetic_prob,
        human_probability=1.0 - synthetic_prob,
        classification="AUTHENTIC" if synthetic_prob < 0.25 else "SYNTHETIC_DEEPFAKE",
        confidence=0.92,
        face_detected=face_detected,
        bounding_box=(50, 50, 100, 100) if face_detected else None,
        anomaly_heatmap_grid=[[0.1] * 7] * 7,
        inference_latency_ms=8.0,
        original_dimensions=(224, 224),
    )


def create_mock_liveness_result(liveness_score: float = 0.90) -> LivenessResult:
    """Helper to create a mock LivenessResult."""
    return LivenessResult(
        liveness_score=liveness_score,
        is_biologically_live=bool(liveness_score >= 0.50),
        inference_latency_ms=6.0,
    )


def test_verified_human_scoring() -> None:
    """Verify authentic inputs yield high Human Trust (>80%) and VERIFIED_HUMAN status."""
    calc = TrustScoreCalculator()
    v_pred = create_mock_voice_prediction(synthetic_prob=0.05)
    i_pred = create_mock_image_prediction(synthetic_prob=0.05)
    l_res = create_mock_liveness_result(liveness_score=0.95)

    result = calc.calculate(voice_pred=v_pred, image_pred=i_pred, liveness_res=l_res)
    assert result.human_trust_score >= 80.0
    assert result.synthetic_threat_score <= 20.0
    assert result.threat_level == "VERIFIED_HUMAN"
    assert result.confidence >= 0.70


def test_high_risk_spoof_scoring() -> None:
    """Verify high synthetic clone probabilities trigger HIGH_RISK_SPOOF."""
    calc = TrustScoreCalculator()
    v_pred = create_mock_voice_prediction(synthetic_prob=0.92)
    i_pred = create_mock_image_prediction(synthetic_prob=0.88)
    l_res = create_mock_liveness_result(liveness_score=0.10)

    result = calc.calculate(voice_pred=v_pred, image_pred=i_pred, liveness_res=l_res)
    assert result.synthetic_threat_score >= 80.0
    assert result.human_trust_score <= 20.0
    assert result.threat_level == "HIGH_RISK_SPOOF"
    assert "VOCAL_CLONE_SYNTHETIC_TIMBRE_DETECTED" in result.threat_indicators
    assert "FACIAL_FORGERY_PIXEL_ANOMALY_DETECTED" in result.threat_indicators
    assert "ABSENT_PHYSIOLOGICAL_LIVENESS_SIGNATURE" in result.threat_indicators


def test_snr_attenuation_weighting() -> None:
    """Verify low SNR audio reduces voice weight and increases relative liveness reliance."""
    calc = TrustScoreCalculator(FusionConfig(nominal_snr_db=18.0))
    clean_v = create_mock_voice_prediction(synthetic_prob=0.1, snr_db=22.0)
    noisy_v = create_mock_voice_prediction(synthetic_prob=0.1, snr_db=3.0)
    l_res = create_mock_liveness_result(liveness_score=0.80)

    clean_res = calc.calculate(voice_pred=clean_v, liveness_res=l_res)
    noisy_res = calc.calculate(voice_pred=noisy_v, liveness_res=l_res)

    assert clean_res.modality_weights["voice"] > noisy_res.modality_weights["voice"]
    assert "LOW_AUDIO_SIGNAL_TO_NOISE_RATIO" in noisy_res.threat_indicators


def test_empty_predictions_exception() -> None:
    """Verify ValueError is raised if all inputs are None."""
    calc = TrustScoreCalculator()
    with pytest.raises(ValueError):
        calc.calculate(voice_pred=None, image_pred=None, liveness_res=None)
