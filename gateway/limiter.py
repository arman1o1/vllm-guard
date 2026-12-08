from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

from gateway.config import RateLimitConfig, config


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a token-bucket acquisition attempt."""

    allowed: bool
    retry_after: float = 0.0


class TokenBucketLimiter:
    """Per-API-key async token-bucket rate limiter using a monotonic clock."""

    def __init__(
        self,
        rate_limits: dict[str, RateLimitConfig] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate_limits = rate_limits
        self._clock = clock
        # Maps api_key -> (remaining_tokens, last_update_monotonic)
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = asyncio.Lock()

    def _resolve_limit(self, tier: str) -> RateLimitConfig | None:
        limits = self._rate_limits if self._rate_limits is not None else config.rate_limits
        return limits.get(tier) or limits.get("standard")

    async def acquire_with_info(self, api_key: str, tier: str) -> RateLimitDecision:
        """Attempt to consume 1 token and return both admission and retry-after delay."""
        limit = self._resolve_limit(tier)
        if limit is None:
            return RateLimitDecision(allowed=True, retry_after=0.0)

        rate_per_sec = limit.rate / 60.0
        burst = float(limit.burst)

        async with self.lock:
            now = self._clock()
            if api_key not in self.buckets:
                # Consume 1 token immediately on first request
                self.buckets[api_key] = (max(0.0, burst - 1.0), now)
                return RateLimitDecision(allowed=True, retry_after=0.0)

            tokens, last_update = self.buckets[api_key]
            elapsed = max(0.0, now - last_update)
            replenished = elapsed * rate_per_sec
            new_tokens = min(burst, tokens + replenished)

            if new_tokens >= 1.0:
                self.buckets[api_key] = (new_tokens - 1.0, now)
                return RateLimitDecision(allowed=True, retry_after=0.0)

            self.buckets[api_key] = (new_tokens, now)
            deficit = 1.0 - new_tokens
            retry_after = deficit / rate_per_sec if rate_per_sec > 0 else 1.0
            return RateLimitDecision(allowed=False, retry_after=retry_after)

    async def acquire(self, api_key: str, tier: str) -> bool:
        """Attempt to consume 1 token for ``api_key`` under ``tier``."""
        decision = await self.acquire_with_info(api_key, tier)
        return decision.allowed

    def get_tokens(self, api_key: str) -> float:
        """Return the last recorded token count for ``api_key``."""
        bucket = self.buckets.get(api_key)
        return bucket[0] if bucket is not None else 0.0
