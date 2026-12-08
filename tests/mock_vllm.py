from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] mock-vllm: %(message)s",
)
logger = logging.getLogger("mock-vllm")

app = FastAPI(title="Mock vLLM Engine")

# Simulated state
active_requests = 0
waiting_requests = 0


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": "mock-qwen", "object": "model"}]}


@app.get("/metrics")
async def metrics() -> StreamingResponse:
    """Serve mock Prometheus metrics based on active load."""
    gpu_cache_usage = min(1.0, active_requests * 0.15)
    prometheus_data = (
        "# HELP vllm_num_requests_running Number of running requests\n"
        "# TYPE vllm_num_requests_running gauge\n"
        f"vllm_num_requests_running {active_requests}\n\n"
        "# HELP vllm_num_requests_waiting Number of waiting requests\n"
        "# TYPE vllm_num_requests_waiting gauge\n"
        f"vllm_num_requests_waiting {waiting_requests}\n\n"
        "# HELP vllm_gpu_cache_usage_factor GPU KV cache usage factor\n"
        "# TYPE vllm_gpu_cache_usage_factor gauge\n"
        f"vllm_gpu_cache_usage_factor {gpu_cache_usage:.2f}\n"
    )
    return StreamingResponse(
        iter([prometheus_data.encode("utf-8")]),
        media_type="text/plain",
    )


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> StreamingResponse | dict[str, Any]:
    """Simulate a chat completion endpoint with realistic token streaming delays."""
    global active_requests, waiting_requests

    body = await request.json()
    stream = bool(body.get("stream", False))

    if active_requests >= 4:
        waiting_requests += 1
        logger.info("Mock queueing request. Waiting requests: %d", waiting_requests)
        try:
            while active_requests >= 4:
                await asyncio.sleep(0.05)
        finally:
            waiting_requests = max(0, waiting_requests - 1)

    active_requests += 1
    logger.info("Processing request. Active requests: %d", active_requests)

    async def response_stream() -> AsyncIterator[bytes]:
        global active_requests
        try:
            await asyncio.sleep(0.2)
            for i in range(10):
                await asyncio.sleep(0.05)
                chunk = (
                    f'data: {{"choices": [{{"delta": {{"content": " token_{i}"}}, '
                    f'"finish_reason": null}}]}}\n\n'
                )
                yield chunk.encode("utf-8")
            yield b"data: [DONE]\n\n"
        except asyncio.CancelledError:
            logger.info("Generation cancelled by client disconnect")
            raise
        finally:
            active_requests = max(0, active_requests - 1)
            logger.info("Request completed. Active requests: %d", active_requests)

    if stream:
        return StreamingResponse(response_stream(), media_type="text/event-stream")

    try:
        await asyncio.sleep(0.7)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello! I am a mock LLM response.",
                    }
                }
            ]
        }
    finally:
        active_requests = max(0, active_requests - 1)


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting mock vLLM engine on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
