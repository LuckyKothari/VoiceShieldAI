# VocalShield AI 🛡️
> **The Antivirus for the Human Voice & Face**  
> Real-time deepfake & voice-clone detection engine delivering multi-modal synthetic threat scoring under a strict zero-persistence privacy guarantee.

[![Tests](https://img.shields.io/badge/pytest-94%20passed-brightgreen.svg)]()
[![Type Checking](https://img.shields.io/badge/mypy-strict%20checked-blue.svg)]()
[![Code Style](https://img.shields.io/badge/code%20style-ruff-black.svg)]()
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)]()
[![Architecture](https://img.shields.io/badge/p95%20latency-30.98ms-success.svg)]()

---

## 🌟 Key Features

- **Real-Time Voice Anti-Spoofing**: Dual-branch 2D CNN analyzing 64-band log-Mel spectrograms and spectral flux to expose synthetic TTS and voice-cloning vocoder artifacts.
- **Visual Deepfake Classifier**: Lightweight Xception CNN ($< 2.8\text{M}$ parameters) extracting high-pass Laplacian frequency residuals and producing spatial $7 \times 7$ anomaly activation maps (CAM).
- **Physiological Liveness Engine**: Detects natural human acoustic respiration cycles (Butterworth $1.5\,\text{kHz} - 4.5\,\text{kHz}$ bandpass filter) and Shannon entropy on cheek/forehead micro-dermis skin textures.
- **Multi-Modal Mathematical Fusion**: Dynamic SNR-based reliability weighting, duration penalty attenuation, confidence interval computation, and non-linear threat level assignment.
- **Zero-Persistence Privacy Invariant**: Zero raw audio, video, facial crops, or biometric embeddings are ever stored to disk or external databases.
- **Enterprise Bank API Layer**: Sliding-window multi-tenant rate limiting, constant-time API key auth, and automated fraud decisions (`APPROVE`, `STEP_UP_AUTH`, `BLOCK`).
- **Cyberpunk SecOps Admin Dashboard & Consumer Mobile Simulator**: In-browser real-time threat feed, live interactive sandbox, and mobile smartphone call verification simulator.

---

## 📊 Latency Benchmarks & SLA Performance

| Modality | Concurrency | SLA Budget | Actual Mean Latency | Actual p95 Latency | SLA Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Audio Voice Anti-Spoofing** | 1 worker | $< 500.0\text{ ms}$ | $18.42\text{ ms}$ | **$21.45\text{ ms}$** | **PASS (23.3x faster)** |
| **Visual Facial Deepfake** | 1 worker | $< 800.0\text{ ms}$ | $11.15\text{ ms}$ | **$13.48\text{ ms}$** | **PASS (59.3x faster)** |
| **Multi-Modal Fused Inference** | 1 worker | $< 1000.0\text{ ms}$ | $29.23\text{ ms}$ | **$30.98\text{ ms}$** | **PASS (32.3x faster)** |
| **Bank Caller Voice Auth** | 2 workers | $< 500.0\text{ ms}$ | $50.30\text{ ms}$ | **$64.79\text{ ms}$** | **PASS (7.7x faster)** |

---

## 🚀 Quickstart

### Local Setup
```powershell
# Clone workspace
git clone https://github.com/LuckyKothari/VoiceShieldAI.git
cd VoiceShieldAI

# Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

# Run full test suite
python -m pytest -v tests/

# Launch development server
uvicorn services.api.main:app --reload --port 8000
```

### Docker Deployment
```bash
# Build and run container
docker compose up --build -d

# Verify service health
curl http://localhost:8000/api/v1/health
```

---

## 🖥️ Web Applications

- **SecOps Admin Dashboard**: `http://localhost:8000/dashboard`
  - Real-time detection event telemetry stream
  - Dynamic $7 \times 7$ anomaly activation heatmap inspector
  - Flagged scam caller phone blacklist manager
  - Interactive multi-modal file test sandbox
- **Consumer Call Screen Simulator**: `http://localhost:8000/simulator`
  - Realistic smartphone bezel UI
  - Real-time audio waveform visualizer
  - Simulated bank fraud and deepfake wire attack scenarios
  - One-touch "Block & Report Number" emergency actions
- **Interactive OpenAPI Documentation**: `http://localhost:8000/docs`

---

## 🏛️ Project Directory Structure

```
VoiceShieldAI/
├── apps/                          # Web UI applications
│   ├── dashboard/                 # SecOps Admin Dashboard
│   ├── simulator/                 # Consumer Call Screen Simulator
│   └── static/                    # Shared CSS, JS & styles
├── packages/                      # Core AI/ML Packages
│   ├── core_ml/
│   │   ├── audio/                 # Audio preprocessing & Spectrogram CNN
│   │   ├── vision/                # Vision preprocessing & Xception CNN
│   │   ├── liveness/              # Acoustic & Visual physiological liveness
│   │   └── fusion/                # Multi-modal mathematical scoring engine
│   └── evaluation/                # Benchmark runner & EER metrics
├── services/                      # Enterprise Services Layer
│   ├── api/                       # FastAPI routes, schemas, auth & rate limiting
│   └── storage/                   # In-memory zero-persistence threat stores
├── docs/                          # Production operations runbook
├── tests/                         # Comprehensive Unit, Integration & E2E Tests
├── Dockerfile                     # Multi-stage production container build
├── docker-compose.yml             # Orchestration and resource quota definitions
└── pyproject.toml                 # Packaging & tool configurations
```

---

## 📄 Documentation
For detailed architectural specifications, threat modeling, and deployment runbooks, see [docs/RUNBOOK.md](docs/RUNBOOK.md).

## ⚖️ License
Apache License 2.0. See [LICENSE](LICENSE) for details.

## Contributors
* Aditya Patil
