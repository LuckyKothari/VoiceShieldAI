"""Unit tests for ThreatLogStore and FlaggedNumberStore."""

from datetime import UTC, datetime, timedelta

from services.storage.flagged_store import FlaggedNumberStore
from services.storage.models import ThreatEvent
from services.storage.threat_store import ThreatLogStore


def test_threat_log_store_logging_and_filtering() -> None:
    """Verify logging events and querying by threat level and modality."""
    store = ThreatLogStore()
    store.clear()

    e1 = ThreatEvent(
        event_id="evt_01",
        timestamp=datetime.now(UTC) - timedelta(minutes=5),
        modality="audio",
        human_trust_score=95.0,
        synthetic_threat_score=5.0,
        threat_level="VERIFIED_HUMAN",
        confidence=0.90,
        threat_indicators=[],
        processing_latency_ms=12.5,
    )
    e2 = ThreatEvent(
        event_id="evt_02",
        timestamp=datetime.now(UTC),
        modality="multimodal",
        human_trust_score=10.0,
        synthetic_threat_score=90.0,
        threat_level="HIGH_RISK_SPOOF",
        confidence=0.95,
        threat_indicators=["VOCAL_CLONE_SYNTHETIC_TIMBRE_DETECTED"],
        processing_latency_ms=28.0,
    )

    store.log_event(e1)
    store.log_event(e2)

    # Query all
    events, total = store.query_events()
    assert total == 2
    assert len(events) == 2
    # Newest first
    assert events[0].event_id == "evt_02"

    # Filter by threat_level
    spoofs, spoof_total = store.query_events(threat_level="HIGH_RISK_SPOOF")
    assert spoof_total == 1
    assert spoofs[0].event_id == "evt_02"

    # Filter by modality
    audio_events, audio_total = store.query_events(modality="audio")
    assert audio_total == 1
    assert audio_events[0].event_id == "evt_01"


def test_threat_log_statistics_calculation() -> None:
    """Verify threat telemetry statistics aggregation."""
    store = ThreatLogStore()
    store.clear()

    # Empty stats
    empty_stats = store.get_statistics()
    assert empty_stats.total_scans == 0
    assert empty_stats.deepfake_detection_rate_pct == 0.0

    # Add 4 events: 2 human, 1 suspicious, 1 high risk spoof
    store.log_event(
        ThreatEvent(
            event_id="e1",
            modality="audio",
            human_trust_score=90.0,
            synthetic_threat_score=10.0,
            threat_level="VERIFIED_HUMAN",
            confidence=0.9,
            threat_indicators=[],
            processing_latency_ms=10.0,
        )
    )
    store.log_event(
        ThreatEvent(
            event_id="e2",
            modality="audio",
            human_trust_score=85.0,
            synthetic_threat_score=15.0,
            threat_level="VERIFIED_HUMAN",
            confidence=0.85,
            threat_indicators=[],
            processing_latency_ms=12.0,
        )
    )
    store.log_event(
        ThreatEvent(
            event_id="e3",
            modality="image",
            human_trust_score=60.0,
            synthetic_threat_score=40.0,
            threat_level="SUSPICIOUS_LOW_CONFIDENCE",
            confidence=0.7,
            threat_indicators=["ELEVATED_SPATIAL_LAPLACIAN_GRADIENT_ANOMALIES"],
            processing_latency_ms=15.0,
        )
    )
    store.log_event(
        ThreatEvent(
            event_id="e4",
            modality="multimodal",
            human_trust_score=5.0,
            synthetic_threat_score=95.0,
            threat_level="HIGH_RISK_SPOOF",
            confidence=0.98,
            threat_indicators=["VOCAL_CLONE_SYNTHETIC_TIMBRE_DETECTED", "ABSENT_PHYSIOLOGICAL_LIVENESS_SIGNATURE"],
            processing_latency_ms=30.0,
        )
    )

    stats = store.get_statistics()
    assert stats.total_scans == 4
    assert stats.verified_human_scans == 2
    assert stats.high_risk_spoofs_blocked == 1
    assert stats.deepfakes_detected == 1
    assert stats.deepfake_detection_rate_pct == 25.0
    assert stats.threat_level_distribution["VERIFIED_HUMAN"] == 2
    assert stats.threat_level_distribution["HIGH_RISK_SPOOF"] == 1
    assert "VOCAL_CLONE_SYNTHETIC_TIMBRE_DETECTED" in stats.top_threat_indicators


def test_flagged_number_store_lifecycle() -> None:
    """Verify phone normalization, flagging, incident increment, and unflagging."""
    flagged = FlaggedNumberStore()
    flagged.clear()

    raw_phone = "(202) 555-0199"
    assert flagged.is_flagged(raw_phone) is None

    # Flag number
    rec = flagged.flag_number(
        raw_phone=raw_phone,
        reason="AI Voice Clone Vishing Scam targeting executive credentials",
        threat_level="HIGH_RISK_SPOOF",
        reporter_id="soc_analyst_01",
    )
    assert rec.phone_number == "+12025550199"
    assert rec.incident_count == 1
    assert rec.is_active is True

    # Check status
    found = flagged.is_flagged("+12025550199")
    assert found is not None
    assert found.incident_count == 1

    # Second incident from same caller
    rec2 = flagged.flag_number(
        raw_phone="+1 (202) 555-0199",
        reason="Repeated deepfake impersonation attempt",
    )
    assert rec2.incident_count == 2

    # Listing
    records, total = flagged.list_flagged()
    assert total == 1
    assert records[0].phone_number == "+12025550199"

    # Unflag
    removed = flagged.unflag_number(raw_phone)
    assert removed is True
    assert flagged.is_flagged(raw_phone) is None
