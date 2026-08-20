"""HTTP Integration Tests for SecOps Threat Intelligence & Flagged Numbers APIs."""

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from services.api.dependencies import get_flagged_store, get_threat_log_store
from services.api.main import app


def generate_wav_payload(duration: float = 2.0, sr: int = 16000) -> bytes:
    """Generate in-memory WAV byte stream."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.5 * np.sin(2 * np.pi * 300 * t)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_threat_events_and_stats_api() -> None:
    """Verify threat events query and real-time SecOps stats endpoints."""
    # Reset in-memory stores for clean test state
    threat_store = get_threat_log_store()
    threat_store.clear()

    with TestClient(app) as client:
        # 1. Check empty stats
        stats_resp = client.get("/api/v1/threats/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_scans"] == 0

        # 2. Perform an audio analysis request (should automatically log an event)
        wav_bytes = generate_wav_payload()
        files = {"audio_file": ("sample_vocal.wav", wav_bytes, "audio/wav")}
        analysis_resp = client.post("/api/v1/analyze/audio", files=files)
        assert analysis_resp.status_code == 200

        # 3. Check that event is in the audit log
        events_resp = client.get("/api/v1/threats/events")
        assert events_resp.status_code == 200
        events_data = events_resp.json()
        assert events_data["total_count"] == 1
        assert len(events_data["events"]) == 1
        assert events_data["events"][0]["modality"] == "audio"

        # 4. Check that stats updated
        updated_stats_resp = client.get("/api/v1/threats/stats")
        assert updated_stats_resp.status_code == 200
        updated_stats = updated_stats_resp.json()
        assert updated_stats["total_scans"] == 1
        assert updated_stats["avg_human_trust_score"] > 0.0


def test_flagged_number_api_lifecycle() -> None:
    """Verify flagging, status checking, listing, and unflagging via HTTP."""
    flagged_store = get_flagged_store()
    flagged_store.clear()

    with TestClient(app) as client:
        test_number = "+1 (800) 555-0144"
        norm_number = "+18005550144"

        # 1. Check non-flagged number
        chk_resp = client.get(f"/api/v1/threats/flagged/{norm_number}")
        assert chk_resp.status_code == 200
        assert chk_resp.json()["is_flagged"] is False

        # 2. Flag the number
        flag_payload = {
            "phone_number": test_number,
            "reason": "AI Voice Clone Impersonation of Bank Fraud Department",
            "threat_level": "HIGH_RISK_SPOOF",
            "reporter_id": "tier1_soc",
        }
        create_resp = client.post("/api/v1/threats/flagged", json=flag_payload)
        assert create_resp.status_code == 201
        created_data = create_resp.json()
        assert created_data["phone_number"] == norm_number
        assert created_data["incident_count"] == 1

        # 3. Check status again
        chk_resp2 = client.get(f"/api/v1/threats/flagged/{norm_number}")
        assert chk_resp2.status_code == 200
        assert chk_resp2.json()["is_flagged"] is True
        assert chk_resp2.json()["record"]["threat_level"] == "HIGH_RISK_SPOOF"

        # 4. List flagged numbers
        list_resp = client.get("/api/v1/threats/flagged")
        assert list_resp.status_code == 200
        list_data = list_resp.json()
        assert list_data["total_count"] == 1
        assert list_data["flagged_numbers"][0]["phone_number"] == norm_number

        # 5. Unflag the number
        del_resp = client.delete(f"/api/v1/threats/flagged/{norm_number}")
        assert del_resp.status_code == 200
        assert del_resp.json()["success"] is True

        # 6. Verify unflagged
        chk_resp3 = client.get(f"/api/v1/threats/flagged/{norm_number}")
        assert chk_resp3.status_code == 200
        assert chk_resp3.json()["is_flagged"] is False
