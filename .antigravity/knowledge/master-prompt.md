# VocalShield AI — Master Framework & Context

This document contains the foundational architectural constraints, engineering standards, and product goals for VocalShield AI ("The antivirus for the human voice — and face").

## Problem & Solution Overview
- Real-time deepfake & voice clone detection (Human vs. Synthetic).
- Target: Financial fraud, vishing scams, impersonation, virtual kidnapping.
- Multimodal: Audio frequency artifact analysis + Visual pixel/GAN artifact analysis + Physiological liveness signals (breath patterns, blink/texture cadence).
- Dual Deployment: High-throughput low-latency Bank API + Consumer real-time Trust Score interface.

## Non-Functional Guardrails
- **Zero Raw Media Persistence**: Threat logs and flagged identifiers only. Raw biometric audio/video buffers exist purely in memory during inference.
- **Latency Budget**: Sub-second p95 inference response time.
- **Evaluation**: EER (Equal Error Rate), FAR (False Accept Rate), FRR (False Reject Rate).
- **Standards**: Python 3.11+, typed APIs, OpenAPI sync, Dockerized execution, pytest suites.
