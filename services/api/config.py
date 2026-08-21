"""Application Configuration Module for VocalShield AI."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Core application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # General App Info
    app_name: str = "VocalShield AI"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    port: int = 8000
    host: str = "0.0.0.0"

    # Zero-Persistence Policy Guardrail
    enforce_zero_raw_storage: bool = True

    # Latency & Timeout Budgets (Milliseconds)
    audio_inference_timeout_ms: int = 3000
    image_inference_timeout_ms: int = 3000
    multimodal_inference_timeout_ms: int = 5000

    # Security & Auth
    jwt_secret_key: str = "vocalshield_default_development_secret_key_32bytes_min"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    bank_api_rate_limit_per_minute: int = 120

    # Database (Threat Logs Only)
    database_url: str = "postgresql+asyncpg://vocalshield_user:vocalshield_pass@localhost:5432/vocalshield_db"

    # ML Inference Settings
    model_device: Literal["cpu", "cuda", "mps"] = "cpu"
    voice_model_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    image_model_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    liveness_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    audio_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    image_weight: float = Field(default=0.30, ge=0.0, le=1.0)

    @field_validator("enforce_zero_raw_storage")
    @classmethod
    def validate_zero_storage(cls, v: bool) -> bool:
        """Enforce strict non-negotiable zero raw biometric storage policy."""
        if not v:
            raise ValueError(
                "Violation of Zero-Persistence Invariant: Raw audio/image storage is strictly forbidden."
            )
        return v


@lru_cache
def get_settings() -> AppSettings:
    """Provide a cached singleton instance of AppSettings."""
    return AppSettings()
