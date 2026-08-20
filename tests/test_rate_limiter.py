"""Unit tests for BankRateLimiter sliding-window token bucket."""

import time

from services.api.auth.rate_limiter import BankRateLimiter


def test_rate_limiter_allowance_and_exhaustion() -> None:
    """Verify rate limiter allows requests up to limit and blocks subsequent attempts."""
    limiter = BankRateLimiter()
    limiter.clear()

    client_id = "test_bank_client_1"
    limit = 5

    # First 5 requests must be allowed
    for i in range(limit):
        res = limiter.check_rate_limit(client_id, limit_per_minute=limit, window_seconds=60.0)
        assert res.allowed is True
        assert res.remaining == limit - (i + 1)

    # 6th request must be blocked
    res_blocked = limiter.check_rate_limit(client_id, limit_per_minute=limit, window_seconds=60.0)
    assert res_blocked.allowed is False
    assert res_blocked.remaining == 0
    assert res_blocked.retry_after_seconds > 0


def test_rate_limiter_tenant_isolation() -> None:
    """Verify rate limits are isolated per client/tenant."""
    limiter = BankRateLimiter()
    limiter.clear()

    client_a = "tenant_alpha"
    client_b = "tenant_beta"
    limit = 2

    # Exhaust tenant A
    limiter.check_rate_limit(client_a, limit_per_minute=limit)
    limiter.check_rate_limit(client_a, limit_per_minute=limit)
    res_a = limiter.check_rate_limit(client_a, limit_per_minute=limit)
    assert res_a.allowed is False

    # Tenant B should still be allowed
    res_b = limiter.check_rate_limit(client_b, limit_per_minute=limit)
    assert res_b.allowed is True
    assert res_b.remaining == 1


def test_rate_limiter_sliding_window_reset() -> None:
    """Verify window slides and quota recovers over time."""
    limiter = BankRateLimiter()
    limiter.clear()

    client = "tenant_quick_reset"
    # Short 0.2s window
    limit = 2
    limiter.check_rate_limit(client, limit_per_minute=limit, window_seconds=0.2)
    limiter.check_rate_limit(client, limit_per_minute=limit, window_seconds=0.2)
    assert limiter.check_rate_limit(client, limit_per_minute=limit, window_seconds=0.2).allowed is False

    # Sleep past window
    time.sleep(0.25)

    # Should be allowed again
    res_after = limiter.check_rate_limit(client, limit_per_minute=limit, window_seconds=0.2)
    assert res_after.allowed is True
