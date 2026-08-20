"""Integration Tests for Consumer Call Screen & Verification Simulator."""

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from services.api.main import app


def test_simulator_html_endpoints() -> None:
    """Verify GET /simulator and GET /call-screen deliver consumer call simulator UI."""
    with TestClient(app) as client:
        resp1 = client.get("/simulator")
        assert resp1.status_code == 200
        assert "text/html" in resp1.headers["content-type"]
        assert "Consumer Simulator" in resp1.text
        assert "phone-bezel" in resp1.text

        resp2 = client.get("/call-screen")
        assert resp2.status_code == 200
        assert "text/html" in resp2.headers["content-type"]
        assert "phone-bezel" in resp2.text


def test_simulator_static_assets() -> None:
    """Verify simulator CSS and JS static assets deliver HTTP 200."""
    with TestClient(app) as client:
        css_resp = client.get("/static/css/simulator.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]
        assert "phone-bezel" in css_resp.text

        js_resp = client.get("/static/js/simulator.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers["content-type"] or "application/javascript" in js_resp.headers["content-type"]
        assert "SCENARIOS" in js_resp.text


def test_simulator_scenario_analysis_backend() -> None:
    """Verify backend audio inference works seamlessly for simulated scenario audio streams."""
    with TestClient(app) as client:
        # Synthesize simulated spoof voice stream
        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        signal = 0.5 * np.sin(2 * np.pi * 440 * t)
        buf = io.BytesIO()
        sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")

        files = {"audio_file": ("simulated_call.wav", buf.getvalue(), "audio/wav")}
        resp = client.post("/api/v1/analyze/audio", files=files)
        assert resp.status_code == 200
        data = resp.json()

        assert "human_trust_score" in data
        assert "synthetic_threat_score" in data
        assert data["threat_level"] in ["VERIFIED_HUMAN", "SUSPICIOUS_LOW_CONFIDENCE", "AI_GENERATED_THREAT", "HIGH_RISK_SPOOF"]
