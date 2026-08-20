"""Sliding-Window Rate Limiter for Multi-Tenant Bank APIs."""

import threading
import time
from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends, HTTPException, status

from services.api.auth.api_keys import APIKeyRecord, verify_api_key


@dataclass
class RateLimitResult:
    """Outcome of sliding-window rate limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int
    retry_after_seconds: int


class BankRateLimiter:
    """Thread-safe sliding-window rate limiter per client/tenant ID."""

    def __init__(self) -> None:
        self._requests: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check_rate_limit(
        self,
        client_id: str,
        limit_per_minute: int = 120,
        window_seconds: float = 60.0,
    ) -> RateLimitResult:
        """Evaluate whether a request from client_id is within quota."""
        now = time.time()
        cutoff = now - window_seconds

        with self._lock:
            if client_id not in self._requests:
                self._requests[client_id] = []

            # Purge timestamps outside the active sliding window
            timestamps = [t for t in self._requests[client_id] if t > cutoff]
            self._requests[client_id] = timestamps

            reset_epoch = int(now + window_seconds) if not timestamps else int(timestamps[0] + window_seconds)

            if len(timestamps) < limit_per_minute:
                self._requests[client_id].append(now)
                remaining = max(0, limit_per_minute - len(self._requests[client_id]))
                return RateLimitResult(
                    allowed=True,
                    limit=limit_per_minute,
                    remaining=remaining,
                    reset_epoch=reset_epoch,
                    retry_after_seconds=0,
                )
            else:
                oldest = timestamps[0]
                retry_after = max(1, int(oldest + window_seconds - now))
                return RateLimitResult(
                    allowed=False,
                    limit=limit_per_minute,
                    remaining=0,
                    reset_epoch=int(oldest + window_seconds),
                    retry_after_seconds=retry_after,
                )

    def clear(self) -> None:
        """Reset all rate limiter buckets (used for tests)."""
        with self._lock:
            self._requests.clear()


@lru_cache
def get_rate_limiter() -> BankRateLimiter:
    """Singleton provider for BankRateLimiter."""
    return BankRateLimiter()


async def check_rate_limit_dependency(
    client_record: APIKeyRecord = Depends(verify_api_key),
) -> tuple[APIKeyRecord, RateLimitResult]:
    """Dependency verifying API key and enforcing tenant-specific rate limits."""
    limiter = get_rate_limiter()
    result = limiter.check_rate_limit(
        client_id=client_record.client_id,
        limit_per_minute=client_record.rate_limit_per_minute,
    )

    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded for this API key. Please retry after window reset.",
            headers={
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.reset_epoch),
                "Retry-After": str(result.retry_after_seconds),
            },
        )

    return client_record, result
