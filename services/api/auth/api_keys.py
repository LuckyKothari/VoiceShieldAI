"""Enterprise API Key Authentication & Tenant Management."""

import secrets
import threading
from datetime import UTC, datetime
from functools import lru_cache

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class APIKeyRecord(BaseModel):
    """Metadata representing an authorized enterprise bank client API credential."""

    client_id: str = Field(default_factory=lambda: f"client_{secrets.token_hex(6)}")
    client_name: str
    api_key: str
    role: str = "api_client"  # bank_admin, fraud_analyst, api_client
    rate_limit_per_minute: int = 120
    is_active: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class APIKeyManager:
    """Thread-safe manager for API key provisioning and constant-time validation."""

    def __init__(self) -> None:
        self._keys: dict[str, APIKeyRecord] = {}
        self._lock = threading.Lock()

        # Seed default development key
        self._seed_default_keys()

    def _seed_default_keys(self) -> None:
        """Seed default dev key for local testing."""
        dev_key = "vocalshield_dev_bank_key_secret_2026"
        self._keys[dev_key] = APIKeyRecord(
            client_id="client_dev_bank_01",
            client_name="Global Financial Partners (Dev Tier)",
            api_key=dev_key,
            role="bank_admin",
            rate_limit_per_minute=300,
            is_active=True,
        )

    def register_client(
        self,
        client_name: str,
        role: str = "api_client",
        rate_limit_per_minute: int = 120,
    ) -> APIKeyRecord:
        """Provision a new cryptographically secure API key for an enterprise bank client."""
        raw_key = f"vs_live_{secrets.token_urlsafe(32)}"
        record = APIKeyRecord(
            client_name=client_name,
            api_key=raw_key,
            role=role,
            rate_limit_per_minute=rate_limit_per_minute,
            is_active=True,
        )
        with self._lock:
            self._keys[raw_key] = record
        return record

    def validate_key(self, raw_key: str | None) -> APIKeyRecord | None:
        """Validate API key using constant-time comparison to prevent timing attacks."""
        if not raw_key:
            return None

        with self._lock:
            for stored_key, record in self._keys.items():
                if secrets.compare_digest(stored_key, raw_key) and record.is_active:
                    return record
        return None

    def revoke_key(self, raw_key: str) -> bool:
        """Deactivate an API key."""
        with self._lock:
            if raw_key in self._keys:
                self._keys[raw_key].is_active = False
                return True
        return False

    def clear(self) -> None:
        """Reset key store to initial seeded state (used for tests)."""
        with self._lock:
            self._keys.clear()
            self._seed_default_keys()


@lru_cache
def get_api_key_manager() -> APIKeyManager:
    """Singleton provider for APIKeyManager."""
    return APIKeyManager()


async def verify_api_key(
    raw_key: str | None = Security(api_key_header),
) -> APIKeyRecord:
    """FastAPI security dependency verifying X-API-Key header."""
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing required 'X-API-Key' authentication header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    manager = get_api_key_manager()
    record = manager.validate_key(raw_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or deactivated API key provided in 'X-API-Key' header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return record
