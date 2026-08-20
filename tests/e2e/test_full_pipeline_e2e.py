"""Full End-to-End (E2E) Multi-Modal Bank & SecOps Integration Test."""

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from services.api.auth.api_keys import get_api_key_manager
from services.api.auth.rate_limiter import get_rate_limiter
from services.api.dependencies import get_flagged_store, get_threat_log_store
from services.api.main import app

ADMIN_DEV_KEY = "vocalshield_dev_bank_key_secret_2026"


def generate_e2e_audio_bytes(freq: float = 220.0, duration: float = 2.5, sr: int = 16000) -> bytes:
    """Generate in-memory WAV stream."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.4 * np.sin(2 * np.pi * freq * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def generate_e2e_spoof_audio_bytes(duration: float = 2.0, sr: int = 16000) -> bytes:
    """Generate in-memory synthetic monotonic clone audio stream."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    # Monotonic high pitch synthetic sine
    signal = 0.7 * np.sin(2 * np.pi * 440 * t)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def generate_e2e_face_image_bytes(width: int = 250, height: int = 250) -> bytes:
    """Generate in-memory face JPEG stream."""
    img = Image.new("RGB", (width, height), color=(235, 215, 195))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, width - 40, height - 40], fill=(225, 185, 155))
    draw.ellipse([80, 90, 110, 120], fill=(40, 25, 20))
    draw.ellipse([140, 90, 170, 120], fill=(40, 25, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_full_enterprise_banking_and_secops_e2e() -> None:
    """Complete E2E workflow: Key Provisioning -> Call Auth -> Blacklisting -> Telemetry -> Dashboard."""
    # Reset stores for pure E2E test isolation
    get_api_key_manager().clear()
    get_rate_limiter().clear()
    get_flagged_store().clear()
    get_threat_log_store().clear()

    with TestClient(app) as client:
        # Step 1: Health & Telemetry Verification
        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        # Step 2: Register Enterprise Bank Partner (Barclays Fraud Ops)
        reg_payload = {
            "client_name": "Barclays High-Net-Worth Fraud Team",
            "role": "fraud_analyst",
            "rate_limit_per_minute": 600,
        }
        reg_resp = client.post(
            "/api/v1/bank/register-client",
            json=reg_payload,
            headers={"X-API-Key": ADMIN_DEV_KEY},
        )
        assert reg_resp.status_code == 201
        partner_data = reg_resp.json()
        partner_api_key = partner_data["api_key"]
        assert partner_api_key.startswith("vs_live_")

        # Step 3: Bank Transaction Caller Voice Authorization (Authentic Customer Voice)
        authentic_audio = generate_e2e_audio_bytes()
        tx1_files = {"audio_file": ("cust_call.wav", authentic_audio, "audio/wav")}
        tx1_data = {
            "caller_phone": "+1 (415) 555-0199",
            "transaction_id": "tx_wire_1001",
            "transaction_amount": "50000.0",
        }
        tx1_resp = client.post(
            "/api/v1/bank/verify-transaction-caller",
            data=tx1_data,
            files=tx1_files,
            headers={"X-API-Key": partner_api_key},
        )
        assert tx1_resp.status_code == 200
        tx1_result = tx1_resp.json()
        assert tx1_result["decision"] in ["APPROVE", "STEP_UP_AUTH"]
        assert tx1_result["is_caller_flagged"] is False

        # Step 4: Multi-Modal Direct Ingestion Analysis (Audio + Image)
        img_bytes = generate_e2e_face_image_bytes()
        mm_files = {
            "audio_file": ("caller_voice.wav", authentic_audio, "audio/wav"),
            "image_file": ("caller_id_photo.jpg", img_bytes, "image/jpeg"),
        }
        mm_resp = client.post("/api/v1/analyze/multimodal", files=mm_files)
        assert mm_resp.status_code == 200
        mm_data = mm_resp.json()
        assert "human_trust_score" in mm_data
        assert "synthetic_threat_score" in mm_data
        assert "modality_weights" in mm_data

        # Step 5: Flagged Scam Caller Detection & Immediate Block
        flagged_phone = "+1 (800) 555-0666"
        flag_payload = {
            "phone_number": flagged_phone,
            "reason": "Known deepfake executive impersonation vishing ring",
            "threat_level": "HIGH_RISK_SPOOF",
            "reporter_id": "soc_threat_intel",
        }
        flag_resp = client.post("/api/v1/threats/flagged", json=flag_payload)
        assert flag_resp.status_code == 201

        # Step 6: Bank Call from Flagged Number is Blocked Instantly
        tx2_data = {
            "caller_phone": flagged_phone,
            "transaction_id": "tx_wire_1002",
            "transaction_amount": "250000.0",
        }
        tx2_files = {"audio_file": ("attacker_call.wav", authentic_audio, "audio/wav")}
        tx2_resp = client.post(
            "/api/v1/bank/verify-transaction-caller",
            data=tx2_data,
            files=tx2_files,
            headers={"X-API-Key": partner_api_key},
        )
        assert tx2_resp.status_code == 200
        tx2_result = tx2_resp.json()
        assert tx2_result["decision"] == "BLOCK"
        assert tx2_result["is_caller_flagged"] is True

        # Step 7: SecOps Telemetry Audit Log & Statistics Verification
        stats_resp = client.get("/api/v1/threats/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_scans"] >= 2
        assert stats["p95_processing_latency_ms"] > 0.0

        events_resp = client.get("/api/v1/threats/events")
        assert events_resp.status_code == 200
        events_data = events_resp.json()
        assert events_data["total_count"] >= 2

        # Step 8: Dashboard & Simulator Web Interfaces HTML Delivery
        dash_resp = client.get("/dashboard")
        assert dash_resp.status_code == 200
        assert "VocalShield AI" in dash_resp.text

        sim_resp = client.get("/simulator")
        assert sim_resp.status_code == 200
        assert "Consumer Simulator" in sim_resp.text
