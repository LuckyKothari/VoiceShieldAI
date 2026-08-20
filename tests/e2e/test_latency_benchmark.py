"""Automated Latency and Concurrency Benchmark Test Suite."""

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from packages.evaluation.benchmark_runner import BenchmarkRunner
from services.api.main import app

DEV_KEY = "vocalshield_dev_bank_key_secret_2026"


def create_benchmark_audio() -> bytes:
    """Generate 2-second audio sample."""
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    signal = 0.4 * np.sin(2 * np.pi * 220 * t)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def create_benchmark_image() -> bytes:
    """Generate 224x224 RGB image sample."""
    img = Image.new("RGB", (224, 224), color=(220, 200, 180))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_audio_inference_latency_sla() -> None:
    """Validate Audio Voice Anti-Spoofing p95 latency against SLA budget (< 500ms)."""
    audio_bytes = create_benchmark_audio()

    with TestClient(app) as client:
        def invoke_audio() -> None:
            files = {"audio_file": ("test.wav", audio_bytes, "audio/wav")}
            resp = client.post("/api/v1/analyze/audio", files=files)
            assert resp.status_code == 200

        report = BenchmarkRunner.run_benchmark(
            task_fn=invoke_audio,
            iterations=25,
            budget_sla_ms=500.0,
            modality_name="Audio Anti-Spoofing API",
            concurrency=1,
        )

        assert report.passed_sla is True
        assert report.p95_ms < 500.0


def test_vision_inference_latency_sla() -> None:
    """Validate Visual Facial Deepfake p95 latency against SLA budget (< 800ms)."""
    img_bytes = create_benchmark_image()

    with TestClient(app) as client:
        def invoke_vision() -> None:
            files = {"image_file": ("test.jpg", img_bytes, "image/jpeg")}
            resp = client.post("/api/v1/analyze/image", files=files)
            assert resp.status_code == 200

        report = BenchmarkRunner.run_benchmark(
            task_fn=invoke_vision,
            iterations=25,
            budget_sla_ms=800.0,
            modality_name="Visual Deepfake API",
            concurrency=1,
        )

        assert report.passed_sla is True
        assert report.p95_ms < 800.0


def test_multimodal_fusion_latency_sla() -> None:
    """Validate Multi-Modal Fusion p95 latency against SLA budget (< 1000ms)."""
    audio_bytes = create_benchmark_audio()
    img_bytes = create_benchmark_image()

    with TestClient(app) as client:
        def invoke_multimodal() -> None:
            files = {
                "audio_file": ("test.wav", audio_bytes, "audio/wav"),
                "image_file": ("test.jpg", img_bytes, "image/jpeg"),
            }
            resp = client.post("/api/v1/analyze/multimodal", files=files)
            assert resp.status_code == 200

        report = BenchmarkRunner.run_benchmark(
            task_fn=invoke_multimodal,
            iterations=20,
            budget_sla_ms=1000.0,
            modality_name="Multi-Modal Fusion API",
            concurrency=1,
        )

        assert report.passed_sla is True
        assert report.p95_ms < 1000.0


def test_bank_api_concurrent_latency_sla() -> None:
    """Validate Bank Transaction Verification API under multi-threaded concurrency."""
    audio_bytes = create_benchmark_audio()

    with TestClient(app) as client:
        def invoke_bank_auth() -> None:
            files = {"audio_file": ("tx.wav", audio_bytes, "audio/wav")}
            data = {
                "caller_phone": "+12025550177",
                "transaction_id": "tx_bench_001",
            }
            headers = {"X-API-Key": DEV_KEY}
            resp = client.post(
                "/api/v1/bank/verify-transaction-caller",
                data=data,
                files=files,
                headers=headers,
            )
            assert resp.status_code == 200

        report = BenchmarkRunner.run_benchmark(
            task_fn=invoke_bank_auth,
            iterations=20,
            budget_sla_ms=500.0,
            modality_name="Bank Caller Voice Auth (Concurrent)",
            concurrency=2,
        )

        assert report.passed_sla is True
        assert report.p95_ms < 500.0
