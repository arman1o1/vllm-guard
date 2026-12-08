from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from gateway.config import GatewayConfig, RateLimitConfig
from gateway.proxy import create_app


def _build_mock_backend(
    on_mid_stream: Callable[[], None] | None = None,
) -> tuple[FastAPI, dict[str, int]]:
    backend = FastAPI()
    state = {"completed": 0}

    @backend.get("/health")
    async def health() -> dict[str, str]:
        return {"backend": "healthy"}

    @backend.get("/v1/models")
    async def models() -> dict[str, list[str]]:
        return {"models": ["mock-qwen"]}

    @backend.post("/v1/chat/completions")
    async def completions() -> StreamingResponse:
        async def gen() -> AsyncIterator[bytes]:
            yield b'data: {"token": "hello"}\n\n'
            await asyncio.sleep(0.01)
            if on_mid_stream is not None:
                on_mid_stream()
            yield b"data: [DONE]\n\n"
            state["completed"] += 1

        return StreamingResponse(gen(), media_type="text/event-stream")

    return backend, state


def _make_config() -> GatewayConfig:
    return GatewayConfig(
        vllm_backend_url="http://mock-vllm",
        max_gpu_cache_usage=0.80,
        max_waiting_requests=5,
        max_standard_queue_size=2,
        max_standard_concurrency=1,
        queue_timeout_seconds=0.5,
        rate_limits={
            "premium": RateLimitConfig(rate=600, burst=10),
            "standard": RateLimitConfig(rate=60, burst=2),
        },
        api_keys={
            "sk-prem": "premium",
            "sk-std": "standard",
        },
    )


async def test_auth_passthrough_rate_limit_and_stats() -> None:
    backend, _ = _build_mock_backend()
    backend_transport = httpx.ASGITransport(app=backend)
    async with httpx.AsyncClient(
        transport=backend_transport, base_url="http://mock-vllm"
    ) as backend_client:
        gw_app = create_app(
            _make_config(),
            backend_client=backend_client,
            start_background_tasks=False,
        )
        async with gw_app.router.lifespan_context(gw_app):
            gw_transport = httpx.ASGITransport(app=gw_app)
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gw") as client:
                # Passthrough requires no auth
                r_health = await client.get("/health")
                assert r_health.status_code == 200
                assert r_health.json() == {"backend": "healthy"}

                # Missing / invalid auth -> 401
                r_unauth = await client.post("/v1/chat/completions", json={})
                assert r_unauth.status_code == 401
                assert r_unauth.headers.get("www-authenticate") == "Bearer"

                r_bad_key = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong-key"},
                    json={},
                )
                assert r_bad_key.status_code == 401

                # Standard tier has burst=2 -> 2 succeed, 3rd gets 429 + Retry-After
                std_headers = {"Authorization": "Bearer sk-std"}
                for _ in range(2):
                    r_ok = await client.post("/v1/chat/completions", headers=std_headers, json={})
                    assert r_ok.status_code == 200
                    assert b"hello" in r_ok.content

                r_429 = await client.post("/v1/chat/completions", headers=std_headers, json={})
                assert r_429.status_code == 429
                assert int(r_429.headers["retry-after"]) >= 1

                # Stats endpoint reflects exact counts
                stats = (await client.get("/guard/stats")).json()
                assert stats["unauthorized_401"] == 2
                assert stats["admitted_standard"] == 2
                assert stats["rate_limited_429"] == 1


async def test_load_shedding_503_and_guard_health() -> None:
    backend, _ = _build_mock_backend()
    backend_transport = httpx.ASGITransport(app=backend)
    async with httpx.AsyncClient(
        transport=backend_transport, base_url="http://mock-vllm"
    ) as backend_client:
        gw_app = create_app(
            _make_config(),
            backend_client=backend_client,
            start_background_tasks=False,
        )
        # Simulate overloaded backend metrics
        gw_app.state.metrics_collector.gpu_cache_usage = 0.92
        gw_app.state.metrics_collector.waiting_requests = 7

        async with gw_app.router.lifespan_context(gw_app):
            gw_transport = httpx.ASGITransport(app=gw_app)
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gw") as client:
                # Standard request shed with 503 + Retry-After
                r_std = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-std"},
                    json={},
                )
                assert r_std.status_code == 503
                assert r_std.headers.get("retry-after") == "1"

                # Premium request still admitted
                r_prem = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-prem"},
                    json={},
                )
                assert r_prem.status_code == 200

                # /guard/health reports overload state
                g_health = (await client.get("/guard/health")).json()
                assert g_health["status"] == "ok"
                assert g_health["overloaded"] is True
                assert g_health["gpu_cache_usage"] == pytest.approx(0.92)


async def test_standard_slot_held_until_stream_completes() -> None:
    observed_active_mid_stream: list[int] = []
    gw_holder: list[FastAPI] = []

    def record_active() -> None:
        observed_active_mid_stream.append(gw_holder[0].state.scheduler.active_standard_dispatches)

    backend, state = _build_mock_backend(on_mid_stream=record_active)
    backend_transport = httpx.ASGITransport(app=backend)
    async with httpx.AsyncClient(
        transport=backend_transport, base_url="http://mock-vllm"
    ) as backend_client:
        gw_app = create_app(
            _make_config(),
            backend_client=backend_client,
            start_background_tasks=False,
        )
        gw_holder.append(gw_app)
        async with gw_app.router.lifespan_context(gw_app):
            gw_transport = httpx.ASGITransport(app=gw_app)
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gw") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-std"},
                    json={"stream": True},
                )
                assert resp.status_code == 200
                assert b"hello" in resp.content
                assert b"[DONE]" in resp.content

                # Slot was held during streaming and released once streaming finished
                assert observed_active_mid_stream == [1]
                assert gw_app.state.scheduler.active_standard_dispatches == 0
                assert state["completed"] == 1


async def test_upstream_connection_error_returns_502_and_releases_slot() -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("backend down")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(failing_handler),
        base_url="http://mock-vllm",
    ) as backend_client:
        gw_app = create_app(
            _make_config(),
            backend_client=backend_client,
            start_background_tasks=False,
        )
        async with gw_app.router.lifespan_context(gw_app):
            gw_transport = httpx.ASGITransport(app=gw_app)
            async with httpx.AsyncClient(transport=gw_transport, base_url="http://gw") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer sk-std"},
                    json={},
                )
                assert resp.status_code == 502
                assert gw_app.state.scheduler.active_standard_dispatches == 0
                stats = (await client.get("/guard/stats")).json()
                assert stats["upstream_errors_502"] == 1
