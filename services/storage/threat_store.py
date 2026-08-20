"""Thread-Safe In-Memory Zero-Persistence Threat Log Store."""

import threading
from collections import Counter
from datetime import datetime

import numpy as np

from packages.core_ml.fusion.scoring import ThreatLevel
from services.storage.models import ModalityType, ThreatEvent, ThreatStatistics


class ThreatLogStore:
    """In-memory telemetry and audit log store preserving zero biometric persistence."""

    def __init__(self, max_capacity: int = 10000) -> None:
        self.max_capacity = max_capacity
        self._events: list[ThreatEvent] = []
        self._lock = threading.Lock()

    def log_event(self, event: ThreatEvent) -> ThreatEvent:
        """Append an immutable threat audit event."""
        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_capacity:
                self._events.pop(0)
        return event

    def query_events(
        self,
        threat_level: ThreatLevel | None = None,
        modality: ModalityType | None = None,
        min_synthetic_score: float | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ThreatEvent], int]:
        """Query threat audit records with filtering and pagination."""
        with self._lock:
            filtered = self._events[:]

        if threat_level is not None:
            filtered = [e for e in filtered if e.threat_level == threat_level]

        if modality is not None:
            filtered = [e for e in filtered if e.modality == modality]

        if min_synthetic_score is not None:
            filtered = [e for e in filtered if e.synthetic_threat_score >= min_synthetic_score]

        if start_time is not None:
            filtered = [e for e in filtered if e.timestamp >= start_time]

        if end_time is not None:
            filtered = [e for e in filtered if e.timestamp <= end_time]

        # Sort newest first
        filtered.sort(key=lambda e: e.timestamp, reverse=True)

        total_count = len(filtered)
        paginated = filtered[offset : offset + limit]

        return paginated, total_count

    def get_statistics(self) -> ThreatStatistics:
        """Aggregate real-time threat intelligence and performance statistics."""
        with self._lock:
            events = self._events[:]

        total_scans = len(events)
        if total_scans == 0:
            return ThreatStatistics(
                total_scans=0,
                deepfakes_detected=0,
                deepfake_detection_rate_pct=0.0,
                verified_human_scans=0,
                high_risk_spoofs_blocked=0,
                avg_human_trust_score=0.0,
                p95_processing_latency_ms=0.0,
                threat_level_distribution={
                    "VERIFIED_HUMAN": 0,
                    "SUSPICIOUS_LOW_CONFIDENCE": 0,
                    "AI_GENERATED_THREAT": 0,
                    "HIGH_RISK_SPOOF": 0,
                },
                top_threat_indicators={},
            )

        deepfakes = [e for e in events if e.threat_level in ("AI_GENERATED_THREAT", "HIGH_RISK_SPOOF")]
        verified_humans = [e for e in events if e.threat_level == "VERIFIED_HUMAN"]
        spoofs_blocked = [e for e in events if e.threat_level == "HIGH_RISK_SPOOF"]

        threat_dist = Counter([e.threat_level for e in events])
        # Ensure all tiers are present in dict
        dist_dict = {
            "VERIFIED_HUMAN": threat_dist.get("VERIFIED_HUMAN", 0),
            "SUSPICIOUS_LOW_CONFIDENCE": threat_dist.get("SUSPICIOUS_LOW_CONFIDENCE", 0),
            "AI_GENERATED_THREAT": threat_dist.get("AI_GENERATED_THREAT", 0),
            "HIGH_RISK_SPOOF": threat_dist.get("HIGH_RISK_SPOOF", 0),
        }

        all_indicators: list[str] = []
        for e in events:
            all_indicators.extend(e.threat_indicators)
        top_indicators = dict(Counter(all_indicators).most_common(10))

        trust_scores = [e.human_trust_score for e in events]
        latencies = [e.processing_latency_ms for e in events]

        avg_trust = float(np.mean(trust_scores))
        p95_latency = float(np.percentile(latencies, 95))

        return ThreatStatistics(
            total_scans=total_scans,
            deepfakes_detected=len(deepfakes),
            deepfake_detection_rate_pct=round((len(deepfakes) / total_scans) * 100.0, 2),
            verified_human_scans=len(verified_humans),
            high_risk_spoofs_blocked=len(spoofs_blocked),
            avg_human_trust_score=round(avg_trust, 2),
            p95_processing_latency_ms=round(p95_latency, 2),
            threat_level_distribution=dist_dict,
            top_threat_indicators=top_indicators,
        )

    def clear(self) -> None:
        """Clear all stored audit events (used for unit tests)."""
        with self._lock:
            self._events.clear()
