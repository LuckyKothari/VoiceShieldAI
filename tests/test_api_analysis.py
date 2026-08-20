"""HTTP Integration and Latency Benchmark Tests for FastAPI Analysis Router."""

import io
import time

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from services.api.main import app


def create_test_wav_bytes(duration: float = 3.0, sr: int = 16000) -> bytes:
    """Generate in-memory WAV byte stream."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)
    signal = 0.4 * np.sin(2 * np.pi * 220 * t)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def create_test_jpeg_bytes(width: int = 250, height: int = 250) -> bytes:
    """Generate in-memory JPEG byte stream."""
    img = Image.new("RGB", (width, height), color=(235, 215, 195))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, width - 40, height - 40], fill=(225, 185, 155))
    draw.ellipse([80, 90, 110, 120], fill=(40, 25, 20))
    draw.ellipse([140, 90, 170, 120], fill=(40, 25, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_analyze_audio_endpoint() -> None:
    """Verify POST /api/v1/analyze/audio processes audio bytes in memory and returns 200 OK."""
    with TestClient(app) as client:
        wav_bytes = create_test_wav_bytes()
        files = {"audio_file": ("test_voice.wav", wav_bytes, "audio/wav")}

        response = client.post("/api/v1/analyze/audio", files=files)
        assert response.status_code == 200
        data = response.json()

        assert "request_id" in data
        assert 0.0 <= data["human_trust_score"] <= 100.0
        assert 0.0 <= data["synthetic_threat_score"] <= 100.0
        assert data["threat_level"] in ["VERIFIED_HUMAN", "SUSPICIOUS_LOW_CONFIDENCE", "AI_GENERATED_THREAT", "HIGH_RISK_SPOOF"]
        assert "voice_details" in data
        assert data["voice_details"]["classification"] in ["AUTHENTIC", "SUSPICIOUS", "SYNTHETIC_CLONE"]
        assert data["processing_latency_ms"] > 0.0


def test_analyze_image_endpoint() -> None:
    """Verify POST /api/v1/analyze/image processes image bytes and returns 200 OK."""
    with TestClient(app) as client:
        jpeg_bytes = create_test_jpeg_bytes()
        files = {"image_file": ("test_face.jpg", jpeg_bytes, "image/jpeg")}

        response = client.post("/api/v1/analyze/image", files=files)
        assert response.status_code == 200
        data = response.json()

        assert "request_id" in data
        assert 0.0 <= data["human_trust_score"] <= 100.0
        assert 0.0 <= data["synthetic_threat_score"] <= 100.0
        assert "face_detected" in data
        assert "anomaly_heatmap_grid" in data
        assert len(data["anomaly_heatmap_grid"]) == 7
        assert "image_details" in data
        assert data["processing_latency_ms"] > 0.0


def test_analyze_multimodal_endpoint() -> None:
    """Verify POST /api/v1/analyze/multimodal processes joint audio + image payload."""
    with TestClient(app) as client:
        wav_bytes = create_test_wav_bytes()
        jpeg_bytes = create_test_jpeg_bytes()
        files = {
            "audio_file": ("sample.wav", wav_bytes, "audio/wav"),
            "image_file": ("sample.jpg", jpeg_bytes, "image/jpeg"),
        }

        response = client.post("/api/v1/analyze/multimodal", files=files)
        assert response.status_code == 200
        data = response.json()

        assert 0.0 <= data["human_trust_score"] <= 100.0
        assert "voice_details" in data
        assert "image_details" in data
        assert "liveness_details" in data
        assert "modality_weights" in data
        assert "voice" in data["modality_weights"]
        assert "image" in data["modality_weights"]


def test_unsupported_media_type_audio() -> None:
    """Verify 415 error when sending unsupported MIME type."""
    with TestClient(app) as client:
        files = {"audio_file": ("bad_file.txt", b"plain text data", "text/plain")}
        response = client.post("/api/v1/analyze/audio", files=files)
        assert response.status_code == 415


def test_empty_audio_rejection() -> None:
    """Verify 400 error when sending empty audio file."""
    with TestClient(app) as client:
        files = {"audio_file": ("empty.wav", b"", "audio/wav")}
        response = client.post("/api/v1/analyze/audio", files=files)
        assert response.status_code == 400


def test_models_status_endpoint() -> None:
    """Verify GET /api/v1/models/status returns loaded model information."""
    with TestClient(app) as client:
        response = client.get("/api/v1/models/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "operational"
        assert "voice_spectrogram_cnn" in data["models_loaded"]
        assert "visual_deepfake_cnn" in data["models_loaded"]


def test_multimodal_api_latency_budget() -> None:
    """Benchmark end-to-end HTTP API request latency to verify sub-100ms response time."""
    with TestClient(app) as client:
        wav_bytes = create_test_wav_bytes()
        jpeg_bytes = create_test_jpeg_bytes()
        files = {
            "audio_file": ("sample.wav", wav_bytes, "audio/wav"),
            "image_file": ("sample.jpg", jpeg_bytes, "image/jpeg"),
        }

        # Warmup
        for _ in range(3):
            _ = client.post("/api/v1/analyze/multimodal", files=files)

        latencies: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            resp = client.post("/api/v1/analyze/multimodal", files=files)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            assert resp.status_code == 200

        p95_latency = float(np.percentile(latencies, 95))
        mean_latency = float(np.mean(latencies))
        print(f"\n[HTTP MultiModal API Latency] Mean: {mean_latency:.2f}ms | p95: {p95_latency:.2f}ms")

        assert p95_latency < 100.0, f"API p95 latency ({p95_latency:.2f}ms) exceeded 100ms budget."
