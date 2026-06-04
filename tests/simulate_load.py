import asyncio
import time
import httpx
from typing import List, Dict, Any

GATEWAY_URL = "http://localhost:8001/v1/chat/completions"

PREMIUM_KEY = "sk-premium-token-999"
STANDARD_KEY_1 = "sk-standard-token-111"
STANDARD_KEY_2 = "sk-standard-token-222"

async def make_request(client: httpx.AsyncClient, api_key: str, client_id: int, tier: str) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "qwen",
        "messages": [{"role": "user", "content": "Tell me a joke about distributed systems."}],
        "stream": True
    }
    
    start_time = time.time()
    ttft = 0.0
    status_code = 0
    error_msg = ""
    
    try:
        async with client.stream("POST", GATEWAY_URL, headers=headers, json=payload, timeout=10.0) as response:
            status_code = response.status_code
            if response.status_code == 200:
                # Read the stream in a single loop to avoid StreamConsumed error
                first = True
                async for chunk in response.aiter_bytes():
                    if first and chunk:
                        ttft = time.time() - start_time
                        first = False
            else:
                body = await response.aread()
                error_msg = body.decode("utf-8")
    except Exception as e:
        status_code = -1
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"DEBUG Error for client {client_id} ({tier}): {error_msg}")
        
    duration = time.time() - start_time
    
    return {
        "client_id": client_id,
        "tier": tier,
        "status_code": status_code,
        "ttft": ttft,
        "duration": duration,
        "error": error_msg
    }

async def worker(api_key: str, client_id: int, tier: str, num_requests: int, delay: float) -> List[Dict[str, Any]]:
    results = []
    async with httpx.AsyncClient() as client:
        for _ in range(num_requests):
            res = await make_request(client, api_key, client_id, tier)
            results.append(res)
            await asyncio.sleep(delay)
    return results

async def run_simulation():
    print("=" * 60)
    print("Starting vLLM-Guard Simulation Load Test")
    print("=" * 60)
    print("Configuring workers:")
    print(" - 2 Premium Workers (High Rate)")
    print(" - 8 Standard Workers (Subject to Load-Shedding)")
    print("-" * 60)

    tasks = []
    
    # Spawn Premium Workers
    for i in range(2):
        tasks.append(worker(PREMIUM_KEY, i, "premium", num_requests=10, delay=0.1))
        
    # Spawn Standard Workers
    for i in range(8):
        # alternate keys
        key = STANDARD_KEY_1 if i % 2 == 0 else STANDARD_KEY_2
        tasks.append(worker(key, i + 2, "standard", num_requests=8, delay=0.2))
        
    # Execute concurrently
    all_results_lists = await asyncio.gather(*tasks)
    results = [item for sublist in all_results_lists for item in sublist]
    
    # Process results
    premium_stats = {"success": 0, "429": 0, "503": 0, "other_err": 0, "ttfts": []}
    standard_stats = {"success": 0, "429": 0, "503": 0, "other_err": 0, "ttfts": []}
    
    for r in results:
        stats = premium_stats if r["tier"] == "premium" else standard_stats
        code = r["status_code"]
        if code == 200:
            stats["success"] += 1
            stats["ttfts"].append(r["ttft"])
        elif code == 429:
            stats["429"] += 1
        elif code == 503:
            stats["503"] += 1
        else:
            stats["other_err"] += 1
            
    # Print results summary
    def print_tier_results(name: str, stats: Dict[str, Any]):
        total = stats["success"] + stats["429"] + stats["503"] + stats["other_err"]
        print(f"\nResults for {name.upper()} Tier (Total requests sent: {total}):")
        print(f" - Successful (200 OK):      {stats['success']} ({stats['success']/total*100:.1f}%)")
        print(f" - Rate Limited (429):       {stats['429']} ({stats['429']/total*100:.1f}%)")
        print(f" - Shed / Overloaded (503):  {stats['503']} ({stats['503']/total*100:.1f}%)")
        print(f" - Other Errors:             {stats['other_err']} ({stats['other_err']/total*100:.1f}%)")
        
        if stats["ttfts"]:
            ttfts = sorted(stats["ttfts"])
            avg_ttft = sum(ttfts) / len(ttfts)
            p50 = ttfts[int(len(ttfts) * 0.5)]
            p90 = ttfts[int(len(ttfts) * 0.9)]
            print(f" - TTFT stats for successful runs:")
            print(f"   * Mean TTFT: {avg_ttft*1000:.1f} ms")
            print(f"   * p50 TTFT:  {p50*1000:.1f} ms")
            print(f"   * p90 TTFT:  {p90*1000:.1f} ms")
        else:
            print(" - No successful runs to calculate latency stats.")

    print_tier_results("premium", premium_stats)
    print_tier_results("standard", standard_stats)
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(run_simulation())
