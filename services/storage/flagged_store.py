"""Thread-Safe Flagged Phone Number Store for Deepfake Scam Prevention."""

import re
import threading
from datetime import UTC, datetime

from packages.core_ml.fusion.scoring import ThreatLevel
from services.storage.models import FlaggedNumberRecord


class FlaggedNumberStore:
    """Fast-lookup repository for flagged vishing and synthetic voice spoof phone numbers."""

    def __init__(self) -> None:
        self._store: dict[str, FlaggedNumberRecord] = {}
        self._lock = threading.Lock()

    @staticmethod
    def normalize_phone_number(raw_phone: str) -> str:
        """Sanitize phone number to standard E.164 format or stripped alphanumeric."""
        cleaned = re.sub(r"[^\d+]", "", raw_phone.strip())
        if not cleaned.startswith("+") and len(cleaned) == 10:
            cleaned = "+1" + cleaned
        elif not cleaned.startswith("+"):
            cleaned = "+" + cleaned
        return cleaned

    def is_flagged(self, raw_phone: str) -> FlaggedNumberRecord | None:
        """Check if a phone number is currently in the active flagged list."""
        phone = self.normalize_phone_number(raw_phone)
        with self._lock:
            record = self._store.get(phone)
            if record and record.is_active:
                return record
            return None

    def flag_number(
        self,
        raw_phone: str,
        reason: str,
        threat_level: ThreatLevel = "HIGH_RISK_SPOOF",
        reporter_id: str = "system_detection",
    ) -> FlaggedNumberRecord:
        """Flag or increment incident count for a synthetic spoof / scam phone number."""
        phone = self.normalize_phone_number(raw_phone)
        with self._lock:
            if phone in self._store:
                existing = self._store[phone]
                existing.incident_count += 1
                existing.threat_level = threat_level
                existing.reason = reason
                existing.is_active = True
                existing.flagged_at = datetime.now(UTC)
                return existing

            record = FlaggedNumberRecord(
                phone_number=phone,
                threat_level=threat_level,
                reason=reason,
                reporter_id=reporter_id,
                flagged_at=datetime.now(UTC),
                incident_count=1,
                is_active=True,
            )
            self._store[phone] = record
            return record

    def unflag_number(self, raw_phone: str) -> bool:
        """Remove or deactivate a phone number from the flagged database."""
        phone = self.normalize_phone_number(raw_phone)
        with self._lock:
            if phone in self._store:
                del self._store[phone]
                return True
            return False

    def list_flagged(
        self,
        threat_level: ThreatLevel | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[FlaggedNumberRecord], int]:
        """List active flagged numbers with optional threat level filter and pagination."""
        with self._lock:
            records = list(self._store.values())

        if threat_level is not None:
            records = [r for r in records if r.threat_level == threat_level]

        # Sort by incident count and recency
        records.sort(key=lambda r: (r.incident_count, r.flagged_at), reverse=True)

        total_count = len(records)
        paginated = records[offset : offset + limit]

        return paginated, total_count

    def clear(self) -> None:
        """Clear all stored numbers (used for tests)."""
        with self._lock:
            self._store.clear()
