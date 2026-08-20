"""Integration and Security Tests for Bank Partner API Router."""

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from services.api.auth.api_keys import get_api_key_manager
from services.api.auth.rate_limiter import get_rate_limiter
from services.api.dependencies import get_flagged_store
from services.api.main import app

DEV_API_KEY = "vocalshield_dev_bank_key_secret_2026"


def create_audio_bytes(duration: float = 2.5, sr: int = 16000) -> bytes:
    """Generate in-memory WAV byte buffer."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.4 * np.sin(2 * np.pi * 220 * t)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_bank_verify_unauthorized_without_api_key() -> None:
    """Verify HTTP 401 Unauthorized when X-API-Key header is missing or invalid."""
    with TestClient(app) as client:
        wav_bytes = create_audio_bytes()
        files = {"audio_file": ("caller.wav", wav_bytes, "audio/wav")}
        data = {
            "caller_phone": "+12025550111",
            "transaction_id": "tx_998811",
            "transaction_amount": "5000.0",
        }

        # Missing header
        resp1 = client.post("/api/v1/bank/verify-transaction-caller", data=data, files=files)
        assert resp1.status_code == 401

        # Invalid key
        headers = {"X-API-Key": "invalid_bogus_key"}
        resp2 = client.post("/api/v1/bank/verify-transaction-caller", data=data, files=files, headers=headers)
        assert resp2.status_code == 401


def test_bank_verify_authorized_transaction_decision() -> None:
    """Verify authorized bank caller verification with rate limit headers and valid decision."""
    get_rate_limiter().clear()
    flagged = get_flagged_store()
    flagged.clear()

    with TestClient(app) as client:
        wav_bytes = create_audio_bytes()
        files = {"audio_file": ("caller.wav", wav_bytes, "audio/wav")}
        data = {
            "caller_phone": "+1 (202) 555-0144",
            "transaction_id": "tx_wire_44321",
            "transaction_amount": "25000.0",
        }
        headers = {"X-API-Key": DEV_API_KEY}

        resp = client.post("/api/v1/bank/verify-transaction-caller", data=data, files=files, headers=headers)
        assert resp.status_code == 200

        # Verify rate limit headers
        assert "X-RateLimit-Limit" in resp.headers
        assert "X-RateLimit-Remaining" in resp.headers
        assert "X-RateLimit-Reset" in resp.headers

        payload = resp.json()
        assert payload["transaction_id"] == "tx_wire_44321"
        assert payload["decision"] in ["APPROVE", "STEP_UP_AUTH", "BLOCK"]
        assert 0.0 <= payload["human_trust_score"] <= 100.0
        assert payload["is_caller_flagged"] is False
        assert payload["processing_latency_ms"] > 0.0


def test_bank_verify_blocks_flagged_scam_caller() -> None:
    """Verify incoming calls from flagged numbers are immediately BLOCKED without deep neural compute."""
    flagged = get_flagged_store()
    flagged.clear()
    flagged.flag_number(
        raw_phone="+12025550999",
        reason="Known deepfake CEO fraud vishing ring",
        threat_level="HIGH_RISK_SPOOF",
    )

    with TestClient(app) as client:
        wav_bytes = create_audio_bytes()
        files = {"audio_file": ("caller.wav", wav_bytes, "audio/wav")}
        data = {
            "caller_phone": "+12025550999",
            "transaction_id": "tx_wire_99999",
            "transaction_amount": "50000.0",
        }
        headers = {"X-API-Key": DEV_API_KEY}

        resp = client.post("/api/v1/bank/verify-transaction-caller", data=data, files=files, headers=headers)
        assert resp.status_code == 200
        payload = resp.json()

        assert payload["decision"] == "BLOCK"
        assert payload["is_caller_flagged"] is True
        assert "FLAGGED_SCAM_CALLER_BLACKLIST_MATCH" in payload["threat_indicators"]


def test_register_client_api_key_provisioning() -> None:
    """Verify registering a new bank client provisions a valid API key."""
    key_manager = get_api_key_manager()
    key_manager.clear()

    with TestClient(app) as client:
        headers = {"X-API-Key": DEV_API_KEY}
        payload = {
            "client_name": "JPMorgan Chase Fraud Ops",
            "role": "fraud_analyst",
            "rate_limit_per_minute": 500,
        }

        resp = client.post("/api/v1/bank/register-client", json=payload, headers=headers)
        assert resp.status_code == 201
        data = resp.json()

        assert "client_id" in data
        assert data["client_name"] == "JPMorgan Chase Fraud Ops"
        assert data["api_key"].startswith("vs_live_")
        assert data["rate_limit_per_minute"] == 500

        # Verify the newly provisioned key works for authentication
        new_key = data["api_key"]
        wav_bytes = create_audio_bytes()
        files = {"audio_file": ("caller.wav", wav_bytes, "audio/wav")}
        tx_data = {
            "caller_phone": "+12025550188",
            "transaction_id": "tx_new_partner_01",
        }
        verify_resp = client.post(
            "/api/v1/bank/verify-transaction-caller",
            data=tx_data,
            files=files,
            headers={"X-API-Key": new_key},
        )
        assert verify_resp.status_code == 200
