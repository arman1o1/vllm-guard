from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

GATEWAY_URL = "http://localhost:8001/v1/chat/completions"

PREMIUM_KEY = "sk-premium-token-999"
STANDARD_KEY_1 = "sk-standard-token-111"
STANDARD_KEY_2 = "sk-standard-token-222"


async def make_request(
    client: httpx.AsyncClient,
    api_key: str,
    client_id: int,
    tier: str,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "Tell me a joke about distributed systems."}],
        "stream": True,
    }

    start_time = time.monotonic()
    ttft = 0.0
    status_code = 0
    error_msg = ""

    try:
        async with client.stream(
            "POST", GATEWAY_URL, headers=headers, json=payload, timeout=10.0
        ) as response:
            status_code = response.status_code
            if response.status_code == 200:
                first = True
                async for chunk in response.aiter_bytes():
                    if first and chunk:
                        ttft = time.monotonic() - start_time
                        first = False
            else:
                body = await response.aread()
                error_msg = body.decode("utf-8", errors="replace")
    except Exception as exc:
        status_code = -1
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"DEBUG Error for client {client_id} ({tier}): {error_msg}")

    duration = time.monotonic() - start_time
    return {
        "client_id": client_id,
        "tier": tier,
        "status_code": status_code,
        "ttft": ttft,
        "duration": duration,
        "error": error_msg,
    }


async def worker(
    api_key: str,
    client_id: int,
    tier: str,
    num_requests: int,
    delay: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient() as client:
        for _ in range(num_requests):
            res = await make_request(client, api_key, client_id, tier)
            results.append(res)
            await asyncio.sleep(delay)
    return results


async def run_simulation() -> None:
    print("=" * 60)
    print("Starting vLLM-Guard Simulation Load Test")
    print("=" * 60)
    print("Configuring workers:")
    print(" - 2 Premium Workers (High Rate)")
    print(" - 8 Standard Workers (Subject to Load-Shedding)")
    print("-" * 60)

    tasks = []
    for i in range(2):
        tasks.append(worker(PREMIUM_KEY, i, "premium", num_requests=10, delay=0.1))

    for i in range(8):
        key = STANDARD_KEY_1 if i % 2 == 0 else STANDARD_KEY_2
        tasks.append(worker(key, i + 2, "standard", num_requests=8, delay=0.2))

    all_results_lists = await asyncio.gather(*tasks)
    results = [item for sublist in all_results_lists for item in sublist]

    premium_stats: dict[str, Any] = {
        "success": 0,
        "429": 0,
        "503": 0,
        "other_err": 0,
        "ttfts": [],
    }
    standard_stats: dict[str, Any] = {
        "success": 0,
        "429": 0,
        "503": 0,
        "other_err": 0,
        "ttfts": [],
    }

    for result in results:
        stats = premium_stats if result["tier"] == "premium" else standard_stats
        code = result["status_code"]
        if code == 200:
            stats["success"] += 1
            stats["ttfts"].append(result["ttft"])
        elif code == 429:
            stats["429"] += 1
        elif code == 503:
            stats["503"] += 1
        else:
            stats["other_err"] += 1

    def print_tier_results(name: str, stats: dict[str, Any]) -> None:
        total = stats["success"] + stats["429"] + stats["503"] + stats["other_err"]
        if total == 0:
            print(f"\nResults for {name.upper()} Tier: no requests recorded.")
            return
        ok_pct = stats["success"] / total * 100
        rl_pct = stats["429"] / total * 100
        shed_pct = stats["503"] / total * 100
        err_pct = stats["other_err"] / total * 100
        print(f"\nResults for {name.upper()} Tier (Total requests sent: {total}):")
        print(f" - Successful (200 OK):      {stats['success']} ({ok_pct:.1f}%)")
        print(f" - Rate Limited (429):       {stats['429']} ({rl_pct:.1f}%)")
        print(f" - Shed / Overloaded (503):  {stats['503']} ({shed_pct:.1f}%)")
        print(f" - Other Errors:             {stats['other_err']} ({err_pct:.1f}%)")

        if stats["ttfts"]:
            ttfts = sorted(stats["ttfts"])
            avg_ttft = sum(ttfts) / len(ttfts)
            p50 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.5))]
            p90 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.9))]
            print(" - TTFT stats for successful runs:")
            print(f"   * Mean TTFT: {avg_ttft * 1000:.1f} ms")
            print(f"   * p50 TTFT:  {p50 * 1000:.1f} ms")
            print(f"   * p90 TTFT:  {p90 * 1000:.1f} ms")
        else:
            print(" - No successful runs to calculate latency stats.")

    print_tier_results("premium", premium_stats)
    print_tier_results("standard", standard_stats)
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_simulation())
