import time
import asyncio
from typing import Dict, Tuple
from gateway.config import config

class TokenBucketLimiter:
    def __init__(self):
        # Maps api_key -> (current_tokens, last_update_time)
        self.buckets: Dict[str, Tuple[float, float]] = {}
        self.lock = asyncio.Lock()

    async def acquire(self, api_key: str, tier: str) -> bool:
        # Get rate limits for this tier. Fallback to standard if unknown.
        limit = config.rate_limits.get(tier) or config.rate_limits.get("standard")
        if not limit:
            # If no limits are configured, allow by default
            return True

        rate_per_sec = limit.rate / 60.0
        burst = limit.burst

        async with self.lock:
            now = time.time()
            if api_key not in self.buckets:
                self.buckets[api_key] = (float(burst), now)
                return True

            tokens, last_update = self.buckets[api_key]
            
            # Replenish tokens based on time elapsed
            elapsed = now - last_update
            replenished = elapsed * rate_per_sec
            new_tokens = min(float(burst), tokens + replenished)
            
            if new_tokens >= 1.0:
                self.buckets[api_key] = (new_tokens - 1.0, now)
                return True
            else:
                # Still record the time to not lose fractional replenishment,
                # but keep tokens unchanged
                self.buckets[api_key] = (new_tokens, now)
                return False
                
    def get_tokens(self, api_key: str) -> float:
        if api_key in self.buckets:
            return self.buckets[api_key][0]
        return 0.0
