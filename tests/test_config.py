"""Unit tests for configuration parsing and zero-storage invariants."""

import pytest
from pydantic import ValidationError

from services.api.config import AppSettings


def test_default_settings_initialization() -> None:
    """Verify default settings instantiation and defaults."""
    settings = AppSettings()
    assert settings.app_name == "VocalShield AI"
    assert settings.enforce_zero_raw_storage is True
    assert settings.audio_inference_timeout_ms == 500
    assert settings.image_inference_timeout_ms == 800
    assert settings.multimodal_inference_timeout_ms == 1000


def test_zero_raw_storage_enforcement() -> None:
    """Ensure setting enforce_zero_raw_storage=False raises ValidationError."""
    with pytest.raises(ValidationError) as exc_info:
        AppSettings(enforce_zero_raw_storage=False)
    assert "Violation of Zero-Persistence Invariant" in str(exc_info.value)


def test_threshold_ranges() -> None:
    """Verify weight and threshold constraints [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        AppSettings(voice_model_threshold=1.5)

    with pytest.raises(ValidationError):
        AppSettings(liveness_weight=-0.1)

    valid = AppSettings(voice_model_threshold=0.75, liveness_weight=0.5)
    assert valid.voice_model_threshold == 0.75
    assert valid.liveness_weight == 0.5
