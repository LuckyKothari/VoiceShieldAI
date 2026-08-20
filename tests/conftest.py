"""Pytest fixtures for VocalShield AI test suite."""

from collections.abc import AsyncGenerator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from services.api.config import AppSettings, get_settings
from services.api.main import create_app


def get_test_settings() -> AppSettings:
    """Test environment settings override."""
    return AppSettings(
        environment="test",
        debug=True,
        enforce_zero_raw_storage=True,
        jwt_secret_key="test_secret_key_minimum_32_bytes_test_suite",
    )


@pytest.fixture
def app() -> FastAPI:
    """Application instance for testing with dependency overrides."""
    app_instance = create_app()
    app_instance.dependency_overrides[get_settings] = get_test_settings
    return app_instance


@pytest.fixture
async def async_client(app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP test client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
