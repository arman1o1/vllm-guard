from __future__ import annotations

import pytest

from gateway.config import RateLimitConfig
from gateway.limiter import TokenBucketLimiter


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def test_first_burst_consumes_exact_burst_tokens() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(
        rate_limits={"standard": RateLimitConfig(rate=60, burst=2)},
        clock=clock,
    )

    assert await limiter.acquire("k1", "standard") is True
    assert limiter.get_tokens("k1") == pytest.approx(1.0)
    assert await limiter.acquire("k1", "standard") is True
    assert limiter.get_tokens("k1") == pytest.approx(0.0)

    decision = await limiter.acquire_with_info("k1", "standard")
    assert decision.allowed is False
    assert decision.retry_after == pytest.approx(1.0)


async def test_tokens_refill_over_time_and_cap_at_burst() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(
        rate_limits={"standard": RateLimitConfig(rate=60, burst=3)},  # 1 token/sec
        clock=clock,
    )

    for _ in range(3):
        assert await limiter.acquire("k1", "standard") is True
    assert await limiter.acquire("k1", "standard") is False

    # Advance 0.5s -> still not enough for 1 token, retry_after == 0.5s
    clock.advance(0.5)
    decision = await limiter.acquire_with_info("k1", "standard")
    assert decision.allowed is False
    assert decision.retry_after == pytest.approx(0.5)

    # Advance another 0.5s -> 1.0 token available
    clock.advance(0.5)
    assert await limiter.acquire("k1", "standard") is True

    # Long idle period caps bucket at burst (3.0 -> consumes 1.0 -> 2.0 left)
    clock.advance(100.0)
    assert await limiter.acquire("k1", "standard") is True
    assert limiter.get_tokens("k1") == pytest.approx(2.0)


async def test_unknown_tier_falls_back_to_standard_or_allows() -> None:
    limiter_with_std = TokenBucketLimiter(
        rate_limits={"standard": RateLimitConfig(rate=60, burst=1)},
        clock=FakeClock(),
    )
    assert await limiter_with_std.acquire("k1", "custom") is True
    assert await limiter_with_std.acquire("k1", "custom") is False

    limiter_empty = TokenBucketLimiter(rate_limits={}, clock=FakeClock())
    assert await limiter_empty.acquire("k1", "any") is True
