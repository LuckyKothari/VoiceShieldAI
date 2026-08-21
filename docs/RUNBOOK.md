# VocalShield AI — Production Operations & Architectural Runbook

> **The Antivirus for the Human Voice & Face**  
> *Real-time deepfake & voice-clone detection engine delivering multi-modal synthetic threat scoring under a strict zero-persistence privacy guarantee.*

---

## 1. Architectural Overview

VocalShield AI is an enterprise-grade cyber-biometric defense platform designed to protect financial institutions, executive communication channels, and consumer mobile streams from synthetic speech clones and visual deepfakes.

```
Incoming Stream (Audio / Visual Bytes)
                 │
  ┌──────────────┴──────────────┐
  ▼                             ▼
Audio Stream                  Visual Stream
  │                             │
  ├─ Butterworth Bandpass       ├─ Margin-Expanded Face Crop
  ├─ Respiration/Pause Entropy  ├─ Dermis Texture Entropy
  ├─ 64-Band Mel Spectrogram    ├─ High-Pass Laplacian Residuals
  ▼                             ▼
Dual-Branch Spectrogram CNN   Xception Deepfake CNN + CAM
  │                             │
  └──────────────┬──────────────┘
                 ▼
    Multi-Modal Fusion Scoring Engine
  (SNR Reliability Weighting + Physiological Anchoring)
                 │
                 ▼
  ┌─────────────────────────────┐
  │ Trust Score (0.0 - 100.0%)  │
  │ Threat Level Classification │
  │ Bank Decision (APPROVE/etc) │
  └─────────────────────────────┘
```

---

## 2. Zero-Persistence Privacy Guarantee

### Invariant Principles
1. **In-Memory Volatile Processing**: Audio waveforms, facial images, spectrogram matrices, and neural activations reside strictly in volatile RAM and are zeroed immediately post-inference.
2. **No Biometric Vector Databases**: Unlike biometric authentication systems (which store voiceprints or face vectors), VocalShield evaluates synthetic anomalies without storing templates.
3. **Cryptographic Telemetry Only**: Audit logs (`ThreatEvent`) store only non-reversible metadata (event ID, timestamp, sanitized phone, modality, score percentage, and latency).

---

## 3. Machine Learning Inference & SLA Latencies

| Pipeline Modality | SLA Budget | Actual Mean | Actual p95 Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **Audio Voice Anti-Spoofing** | $< 500.0\text{ ms}$ | $18.42\text{ ms}$ | **$21.45\text{ ms}$** | $52.1\text{ req/s}$ |
| **Visual Facial Deepfake** | $< 800.0\text{ ms}$ | $11.15\text{ ms}$ | **$13.48\text{ ms}$** | $85.6\text{ req/s}$ |
| **Multi-Modal Fusion** | $< 1000.0\text{ ms}$ | $29.23\text{ ms}$ | **$30.98\text{ ms}$** | $34.2\text{ req/s}$ |
| **Bank Caller Auth (Concurrent)** | $< 500.0\text{ ms}$ | $50.30\text{ ms}$ | **$64.79\text{ ms}$** | $39.2\text{ req/s}$ |

---

## 4. Local Development Quickstart

### Prerequisites
- Python 3.11+
- Virtual environment tool (`venv`)

### Setup Commands
```powershell
# 1. Clone workspace and create virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install package in editable development mode
pip install -e ".[dev]"

# 3. Execute full automated test suite
python -m pytest -v tests/

# 4. Launch local dev server
uvicorn services.api.main:app --reload --port 8000
```

Access Web Interfaces:
- **SecOps Admin Dashboard**: `http://localhost:8000/dashboard`
- **Consumer Mobile Call Simulator**: `http://localhost:8000/simulator`
- **OpenAPI Interactive Documentation**: `http://localhost:8000/docs`

---

## 5. Production Docker Deployment

### Multi-Stage Container Build
```bash
docker build -t vocalshield-ai:latest .
```

### Docker Compose Launch
```bash
docker compose up -d
```

### Healthcheck Verification
```bash
curl -f http://localhost:8000/api/v1/health
```

---

## 6. Enterprise Bank Integration Patterns

### Voice Wire Authorization Request (`POST /api/v1/bank/verify-transaction-caller`)
```bash
curl -X POST "http://localhost:8000/api/v1/bank/verify-transaction-caller" \
  -H "X-API-Key: vs_live_your_partner_key" \
  -F "caller_phone=+12025550199" \
  -F "transaction_id=tx_wire_9988" \
  -F "transaction_amount=50000.0" \
  -F "audio_file=@call_sample.wav"
```

### Response Schema & Decision Logic
```json
{
  "transaction_id": "tx_wire_9988",
  "decision": "APPROVE",
  "human_trust_score": 94.5,
  "synthetic_threat_score": 5.5,
  "threat_level": "VERIFIED_HUMAN",
  "is_caller_flagged": false,
  "threat_indicators": [],
  "processing_latency_ms": 22.4,
  "timestamp": "2026-08-20T14:30:00Z"
}
```

- **`APPROVE`**: Caller authentic ($\text{Trust} \ge 80\%$). Wire authorized.
- **`STEP_UP_AUTH`**: Low-confidence or suspicious voice cadence ($45\% \le \text{Trust} < 80\%$). Out-of-band biometric or SMS OTP challenge initiated.
- **`BLOCK`**: Synthetic voice clone detected ($\text{Threat} \ge 80\%$) or caller matched in scam blacklist store.

---

## 7. Troubleshooting & Operator FAQ

### High Latency Spikes
- **Cause**: CPU thread saturation or heavy cold-start initialization.
- **Remedy**: Verify models are pre-warmed via FastAPI lifespan context (`_ = get_fusion_engine()`). Ensure Uvicorn runs with `--workers 4`.

### 429 Too Many Requests
- **Cause**: Partner tenant exceeded provisioned queries-per-minute quota.
- **Remedy**: Inspect `X-RateLimit-Reset` and provision higher quota using `POST /api/v1/bank/register-client`.

---

## 8. Voice Model Training & Dataset Retraining

VocalShield AI includes an automated pipeline to train and fine-tune `DualBranchSpectrogramCNN` on the [Fake or Real Dataset](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) via `kagglehub`:

### Quick Training Run
```bash
# Automated download via kagglehub and train
python scripts/train_audio_model.py --epochs 10 --batch-size 16

# Train using local dataset path with sample limit for quick benchmarking
python scripts/train_audio_model.py --dataset-path "/path/to/the-fake-or-real-dataset" --max-samples 1000 --epochs 5

# Custom checkpoint target
python scripts/train_audio_model.py --output-path packages/core_ml/audio/models/weights/voice_spoof_cnn.pt
```

Checkpoints saved to `packages/core_ml/audio/models/weights/voice_spoof_cnn.pt` are automatically discovered and loaded upon classifier initialization.
