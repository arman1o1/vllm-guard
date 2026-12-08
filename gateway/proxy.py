from __future__ import annotations

import asyncio
import hmac
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass

import httpx
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from gateway.config import GatewayConfig
from gateway.config import config as default_config
from gateway.limiter import TokenBucketLimiter
from gateway.metrics_collector import MetricsCollector
from gateway.scheduler import GatewayScheduler

logger = logging.getLogger("vllm-guard.proxy")

_PASSTHROUGH_PATHS = frozenset({"health", "metrics", "v1/models"})
_EXCLUDED_REQUEST_HEADERS = frozenset({"host", "authorization", "content-length"})
_EXCLUDED_RESPONSE_HEADERS = frozenset({"content-length", "transfer-encoding", "connection"})


@dataclass
class GatewayStats:
    """In-memory counters for gateway admission and proxy outcomes."""

    total_requests: int = 0
    admitted_premium: int = 0
    admitted_standard: int = 0
    rate_limited_429: int = 0
    shed_503: int = 0
    unauthorized_401: int = 0
    upstream_errors_502: int = 0


def _authenticate_request(request: Request, api_keys: dict[str, str]) -> tuple[str, str]:
    """Authenticate Bearer token in constant time and return ``(api_key, tier)``."""
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.lower().startswith("bearer "):
        logger.warning("Missing or invalid Authorization header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    presented_key = auth_header[7:].strip()
    matched_tier: str | None = None
    for configured_key, tier in api_keys.items():
        if hmac.compare_digest(presented_key, configured_key):
            matched_tier = tier
            break

    if matched_tier is None:
        logger.warning("Rejected unauthorized API key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return presented_key, matched_tier


def create_app(
    gateway_config: GatewayConfig | None = None,
    *,
    backend_client: httpx.AsyncClient | None = None,
    metrics_client: httpx.AsyncClient | None = None,
    start_background_tasks: bool = True,
) -> FastAPI:
    """Create and wire a configured vLLM-Guard FastAPI application."""
    cfg = gateway_config if gateway_config is not None else default_config
    collector = MetricsCollector(
        backend_url=cfg.vllm_backend_url,
        polling_interval_ms=cfg.metrics_polling_interval_ms,
        client=metrics_client,
    )
    scheduler = GatewayScheduler(metrics_collector=collector, gateway_config=cfg)
    limiter = TokenBucketLimiter(rate_limits=cfg.rate_limits)
    stats = GatewayStats()

    owns_backend_client = backend_client is None

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info("Initializing vLLM-Guard Gateway...")
        if backend_client is not None:
            application.state.httpx_client = backend_client
        else:
            application.state.httpx_client = httpx.AsyncClient(
                base_url=cfg.vllm_backend_url,
                timeout=cfg.request_timeout_seconds,
            )
        if start_background_tasks:
            await collector.start()
        await scheduler.start()
        try:
            yield
        finally:
            logger.info("Shutting down vLLM-Guard Gateway...")
            await scheduler.stop()
            await collector.stop()
            if owns_backend_client and application.state.httpx_client is not None:
                await application.state.httpx_client.aclose()
                application.state.httpx_client = None

    application = FastAPI(
        title="vLLM-Guard API Gateway",
        description="Dynamic load-shedding and prioritization proxy for vLLM",
        version="0.2.0",
        lifespan=lifespan,
    )
    application.state.config = cfg
    application.state.metrics_collector = collector
    application.state.scheduler = scheduler
    application.state.limiter = limiter
    application.state.stats = stats
    application.state.httpx_client = backend_client

    @application.get("/guard/health")
    async def guard_health() -> dict[str, object]:
        snap = collector.snapshot()
        return {
            "status": "ok",
            "backend_url": cfg.vllm_backend_url,
            "overloaded": scheduler.is_overloaded(),
            "metrics_scrape_ok": snap.last_scrape_ok,
            "gpu_cache_usage": snap.gpu_cache_usage,
            "waiting_requests": snap.waiting_requests,
            "running_requests": snap.running_requests,
            "standard_queue_depth": scheduler.queue_depth,
            "active_standard_dispatches": scheduler.active_standard_dispatches,
        }

    @application.get("/guard/stats")
    async def guard_stats() -> dict[str, int]:
        return asdict(stats)

    @application.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    async def proxy_request(request: Request, path: str) -> StreamingResponse:
        """Catch-all proxy endpoint applying authentication, rate limiting, and shedding."""
        if path in _PASSTHROUGH_PATHS:
            return await _forward_request(application, request, path)

        stats.total_requests += 1

        try:
            api_key, tier = _authenticate_request(request, cfg.api_keys)
        except HTTPException:
            stats.unauthorized_401 += 1
            raise

        decision = await limiter.acquire_with_info(api_key, tier)
        if not decision.allowed:
            stats.rate_limited_429 += 1
            retry_after_secs = max(1, math.ceil(decision.retry_after))
            logger.warning("Rate limit exceeded for tier=%s", tier)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after_secs)},
            )

        admitted = await scheduler.schedule_request(tier)
        if not admitted:
            stats.shed_503 += 1
            logger.warning("Load shedding: request rejected for tier=%s", tier)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server is temporarily overloaded. Please retry shortly.",
                headers={"Retry-After": "1"},
            )

        if tier == "premium":
            stats.admitted_premium += 1
        else:
            stats.admitted_standard += 1

        on_complete: Callable[[], Awaitable[None]] | None = (
            scheduler.release_standard if tier != "premium" else None
        )
        return await _forward_request(application, request, path, on_complete=on_complete)

    return application


async def _forward_request(
    application: FastAPI,
    request: Request,
    path: str,
    *,
    on_complete: Callable[[], Awaitable[None]] | None = None,
) -> StreamingResponse:
    """Forward an incoming HTTP request to vLLM and stream the response back."""
    client: httpx.AsyncClient | None = application.state.httpx_client
    cfg: GatewayConfig = application.state.config
    stats: GatewayStats = application.state.stats

    if client is None:
        if on_complete is not None:
            await on_complete()
        stats.upstream_errors_502 += 1
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gateway HTTP client is not initialized",
        )

    url = f"{cfg.vllm_backend_url}/{path.lstrip('/')}"
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _EXCLUDED_REQUEST_HEADERS
    }
    content = await request.body()

    req = client.build_request(
        method=request.method,
        url=url,
        headers=headers,
        params=request.query_params,
        content=content,
    )

    try:
        resp = await client.send(req, stream=True)
    except httpx.RequestError as exc:
        if on_complete is not None:
            await on_complete()
        stats.upstream_errors_502 += 1
        logger.error("Failed to forward request to vLLM: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to connect to backend vLLM server",
        ) from exc

    response_headers = {
        k: v for k, v in resp.headers.items() if k.lower() not in _EXCLUDED_RESPONSE_HEADERS
    }

    async def stream_generator() -> AsyncIterator[bytes]:
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        except asyncio.CancelledError:
            logger.info("Client disconnected; cancelling upstream request to %s", url)
            raise
        except Exception as exc:
            logger.error("Error streaming response from backend: %s", exc)
            raise
        finally:
            await resp.aclose()
            if on_complete is not None:
                await on_complete()

    return StreamingResponse(
        stream_generator(),
        status_code=resp.status_code,
        headers=response_headers,
        media_type=resp.headers.get("content-type"),
    )


# Default ASGI app for `uvicorn gateway.proxy:app`
app = create_app()
