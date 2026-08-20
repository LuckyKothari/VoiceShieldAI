"""Formal Zero-Persistence Privacy Auditor and Biometric Invariant Test."""

import io
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from services.api.dependencies import get_threat_log_store
from services.api.main import app


def get_disk_media_files(directory: Path) -> set[Path]:
    """Scan directory for forbidden raw media or tensor artifacts."""
    forbidden_extensions = {".wav", ".mp3", ".ogg", ".flac", ".jpg", ".jpeg", ".png", ".webp", ".npy", ".pt", ".pth"}
    found_media: set[Path] = set()

    if not directory.exists():
        return found_media

    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in forbidden_extensions:
            # Exclude pre-existing test fixtures or static assets
            if "apps\\static" not in str(path) and "apps/static" not in str(path):
                found_media.add(path)
    return found_media


def test_zero_raw_media_persistence_audit() -> None:
    """Verify that high-volume multi-modal inferences do not leak media files to disk."""
    workspace_dir = Path(__file__).resolve().parent.parent.parent
    temp_dir = Path(tempfile.gettempdir())

    # Snapshot media files before test
    initial_workspace_media = get_disk_media_files(workspace_dir)
    initial_temp_media = get_disk_media_files(temp_dir)

    with TestClient(app) as client:
        # Perform 20 intensive multi-modal inferences
        sr = 16000
        t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        signal = 0.5 * np.sin(2 * np.pi * 300 * t)
        audio_buf = io.BytesIO()
        sf.write(audio_buf, signal, sr, format="WAV", subtype="PCM_16")
        audio_bytes = audio_buf.getvalue()

        img = Image.new("RGB", (200, 200), color=(200, 180, 160))
        img_buf = io.BytesIO()
        img.save(img_buf, format="JPEG")
        img_bytes = img_buf.getvalue()

        for _ in range(20):
            files = {
                "audio_file": ("caller_voice.wav", audio_bytes, "audio/wav"),
                "image_file": ("caller_face.jpg", img_bytes, "image/jpeg"),
            }
            resp = client.post("/api/v1/analyze/multimodal", files=files)
            assert resp.status_code == 200

    # Snapshot media files after test
    post_workspace_media = get_disk_media_files(workspace_dir)
    post_temp_media = get_disk_media_files(temp_dir)

    # Calculate new media created
    new_media_created = (post_workspace_media - initial_workspace_media) | (post_temp_media - initial_temp_media)
    assert len(new_media_created) == 0, f"Privacy violation! Leaked media files: {new_media_created}"

    # Verify threat log records contain ZERO raw media bytes or embeddings
    threat_store = get_threat_log_store()
    recent_events, _ = threat_store.query_events(limit=50)
    for event in recent_events:
        # Event must only contain metadata
        assert hasattr(event, "event_id")
        assert hasattr(event, "human_trust_score")
        assert hasattr(event, "synthetic_threat_score")
        assert not hasattr(event, "raw_audio")
        assert not hasattr(event, "raw_image")
        assert not hasattr(event, "spectrogram")
        assert not hasattr(event, "biometric_embedding")
