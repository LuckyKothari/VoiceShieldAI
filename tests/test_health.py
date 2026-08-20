"""Integration tests for Health and Telemetry endpoints."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_check_endpoint(async_client: AsyncClient) -> None:
    """Verify GET /api/v1/health returns 200 OK and expected contract."""
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "0.1.0"
    assert data["environment"] == "test"
    assert "timestamp" in data
    assert "components" in data
    assert data["components"]["api"] == "operational"
    assert data["components"]["voice_engine"] == "standby"
    assert data["components"]["image_engine"] == "standby"
    assert data["components"]["database"] == "standby"


@pytest.mark.asyncio
async def test_telemetry_status_endpoint(async_client: AsyncClient) -> None:
    """Verify GET /api/v1/telemetry/status returns system metrics."""
    response = await async_client.get("/api/v1/telemetry/status")
    assert response.status_code == 200

    data = response.json()
    assert "uptime_seconds" in data
    assert "memory_usage_mb" in data
    assert data["uptime_seconds"] >= 0.0
    assert data["memory_usage_mb"] > 0.0
    assert data["zero_raw_storage_enforced"] is True


@pytest.mark.asyncio
async def test_openapi_docs_endpoint(async_client: AsyncClient) -> None:
    """Verify OpenAPI JSON specification endpoint is accessible."""
    response = await async_client.get("/api/v1/openapi.json")
    assert response.status_code == 200

    data = response.json()
    assert data["info"]["title"] == "VocalShield AI API"
    assert "/api/v1/health" in data["paths"]
    assert "/api/v1/telemetry/status" in data["paths"]
