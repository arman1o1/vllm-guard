import asyncio
import logging
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] mock-vllm: %(message)s"
)
logger = logging.getLogger("mock-vllm")

app = FastAPI(title="Mock vLLM Engine")

# Simulated state
active_requests = 0
waiting_requests = 0

@app.get("/metrics")
async def metrics():
    """Serves mock Prometheus metrics based on active load."""
    global active_requests, waiting_requests
    
    # Calculate simulated cache usage based on active requests
    # E.g. each active request takes 15% of cache capacity
    gpu_cache_usage = min(1.0, active_requests * 0.15)
    
    # Format metrics in Prometheus format
    prometheus_data = f"""
# HELP vllm_num_requests_running Number of running requests
# TYPE vllm_num_requests_running gauge
vllm_num_requests_running {active_requests}

# HELP vllm_num_requests_waiting Number of waiting requests
# TYPE vllm_num_requests_waiting gauge
vllm_num_requests_waiting {waiting_requests}

# HELP vllm_gpu_cache_usage_factor GPU KV cache usage factor
# TYPE vllm_gpu_cache_usage_factor gauge
vllm_gpu_cache_usage_factor {gpu_cache_usage:.2f}
"""
    return StreamingResponse(
        iter([prometheus_data.strip().encode("utf-8")]),
        media_type="text/plain"
    )

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """Simulates a chat completion endpoint with realistic token streaming delays."""
    global active_requests, waiting_requests
    
    # Extract request details
    body = await request.json()
    stream = body.get("stream", False)
    
    # Simulate scheduling wait if active requests are high
    if active_requests >= 4:
        waiting_requests += 1
        logger.info(f"Mock queueing request. Waiting requests: {waiting_requests}")
        # Queue wait simulator
        while active_requests >= 4:
            await asyncio.sleep(0.05)
        waiting_requests = max(0, waiting_requests - 1)
        
    active_requests += 1
    logger.info(f"Processing request. Active requests: {active_requests}")
    
    async def response_stream():
        global active_requests
        try:
            # Simulate prefill latency
            await asyncio.sleep(0.2)
            
            # Stream 10 mock tokens
            for i in range(10):
                await asyncio.sleep(0.05)  # Inter-token latency
                chunk = f'data: {{"choices": [{{"delta": {{"content": " token_{i}"}}, "finish_reason": null}}]}}\n\n'
                yield chunk.encode("utf-8")
                
            yield b"data: [DONE]\n\n"
        except asyncio.CancelledError:
            logger.info("Generation cancelled by client disconnect")
            raise
        finally:
            active_requests = max(0, active_requests - 1)
            logger.info(f"Request completed. Active requests: {active_requests}")

    if stream:
        return StreamingResponse(response_stream(), media_type="text/event-stream")
    else:
        # Non-streaming fallback
        await asyncio.sleep(0.7)
        active_requests = max(0, active_requests - 1)
        return {
            "choices": [{"message": {"role": "assistant", "content": "Hello! I am a mock LLM response."}}]
        }

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting mock vLLM engine on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
