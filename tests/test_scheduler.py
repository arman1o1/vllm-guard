from __future__ import annotations

import asyncio

from gateway.config import GatewayConfig
from gateway.metrics_collector import MetricsCollector
from gateway.scheduler import GatewayScheduler


def _make_scheduler(
    *,
    max_gpu_cache_usage: float = 0.8,
    max_waiting_requests: int = 5,
    max_standard_queue_size: int = 2,
    max_standard_concurrency: int = 1,
    queue_timeout_seconds: float = 0.2,
) -> tuple[MetricsCollector, GatewayScheduler]:
    cfg = GatewayConfig(
        max_gpu_cache_usage=max_gpu_cache_usage,
        max_waiting_requests=max_waiting_requests,
        max_standard_queue_size=max_standard_queue_size,
        max_standard_concurrency=max_standard_concurrency,
        queue_timeout_seconds=queue_timeout_seconds,
    )
    collector = MetricsCollector("http://localhost:8000", 100)
    scheduler = GatewayScheduler(collector, gateway_config=cfg)
    return collector, scheduler


async def test_premium_bypasses_overload_while_standard_is_shed() -> None:
    collector, scheduler = _make_scheduler()
    collector.gpu_cache_usage = 0.90

    assert await scheduler.schedule_request("premium") is True
    assert await scheduler.schedule_request("standard") is False


async def test_standard_queues_and_dispatches_on_release() -> None:
    _, scheduler = _make_scheduler(max_standard_concurrency=1, queue_timeout_seconds=1.0)
    await scheduler.start()
    try:
        # First standard request takes the only slot immediately
        assert await scheduler.schedule_request("standard") is True
        assert scheduler.active_standard_dispatches == 1

        # Second standard request waits in queue until the first releases
        waiter = asyncio.create_task(scheduler.schedule_request("standard"))
        await asyncio.sleep(0.03)
        assert not waiter.done()
        assert scheduler.queue_depth == 1

        await scheduler.release_standard()
        assert await waiter is True
        assert scheduler.active_standard_dispatches == 1

        await scheduler.release_standard()
        assert scheduler.active_standard_dispatches == 0
    finally:
        await scheduler.stop()


async def test_standard_queue_full_and_timeout_shed() -> None:
    _, scheduler = _make_scheduler(
        max_standard_concurrency=1,
        max_standard_queue_size=1,
        queue_timeout_seconds=0.1,
    )
    await scheduler.start()
    try:
        assert await scheduler.schedule_request("standard") is True

        # Fills the single queue slot
        queued = asyncio.create_task(scheduler.schedule_request("standard"))
        await asyncio.sleep(0.02)

        # Next request overflows queue and is shed immediately
        assert await scheduler.schedule_request("standard") is False

        # Queued request times out cleanly and is shed
        assert await queued is False
    finally:
        await scheduler.stop()


async def test_stop_unblocks_queued_requests_with_false() -> None:
    _, scheduler = _make_scheduler(max_standard_concurrency=1, queue_timeout_seconds=5.0)
    await scheduler.start()

    assert await scheduler.schedule_request("standard") is True
    waiter = asyncio.create_task(scheduler.schedule_request("standard"))
    await asyncio.sleep(0.02)

    await scheduler.stop()
    assert await waiter is False
