"""Integration Tests for SecOps Web Dashboard and Static Assets."""

from fastapi.testclient import TestClient

from services.api.main import app


def test_dashboard_root_endpoint() -> None:
    """Verify GET / serves the SecOps Dashboard HTML interface."""
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "VocalShield AI" in resp.text
        assert "Security Operations Center" in resp.text
        assert "tab-overview" in resp.text
        assert "tab-sandbox" in resp.text


def test_dashboard_alias_endpoint() -> None:
    """Verify GET /dashboard serves the same dashboard HTML interface."""
    with TestClient(app) as client:
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "VocalShield AI" in resp.text


def test_dashboard_static_css_delivery() -> None:
    """Verify GET /static/css/dashboard.css delivers stylesheet asset."""
    with TestClient(app) as client:
        resp = client.get("/static/css/dashboard.css")
        assert resp.status_code == 200
        assert "text/css" in resp.headers["content-type"]
        assert "--cyan-primary" in resp.text


def test_dashboard_static_js_delivery() -> None:
    """Verify GET /static/js/dashboard.js delivers client-side controller asset."""
    with TestClient(app) as client:
        resp = client.get("/static/js/dashboard.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"] or "application/javascript" in resp.headers["content-type"]
        assert "refreshTelemetry" in resp.text
