from __future__ import annotations

import asyncio
import contextlib
import logging

from gateway.config import GatewayConfig
from gateway.config import config as default_config
from gateway.metrics_collector import MetricsCollector

logger = logging.getLogger("vllm-guard.scheduler")


class GatewayScheduler:
    """Priority-based admission controller and bounded queue for standard traffic."""

    def __init__(
        self,
        metrics_collector: MetricsCollector,
        gateway_config: GatewayConfig | None = None,
    ) -> None:
        self.metrics_collector = metrics_collector
        self.config = gateway_config if gateway_config is not None else default_config
        self.max_queue_size = self.config.max_standard_queue_size
        self.max_standard_concurrency = self.config.max_standard_concurrency
        self.queue_timeout_seconds = self.config.queue_timeout_seconds
        self.standard_queue: asyncio.Queue[asyncio.Future[bool]] = asyncio.Queue(
            maxsize=self.max_queue_size
        )
        self.is_running = False
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._active_standard_dispatches = 0
        self._dispatch_lock = asyncio.Lock()
        self._wakeup_event = asyncio.Event()
        self._was_overloaded = False

    @property
    def active_standard_dispatches(self) -> int:
        return self._active_standard_dispatches

    @property
    def queue_depth(self) -> int:
        return self.standard_queue.qsize()

    async def start(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self._dispatcher_task = asyncio.create_task(self._dispatch_loop())
        logger.info("Scheduler dispatcher loop started.")

    async def stop(self) -> None:
        self.is_running = False
        self._wakeup_event.set()
        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dispatcher_task
            self._dispatcher_task = None

        # Reject any remaining queued requests so waiters never hang on shutdown
        while not self.standard_queue.empty():
            try:
                future = self.standard_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not future.done():
                future.set_result(False)
            self.standard_queue.task_done()

        logger.info("Scheduler dispatcher loop stopped.")

    def is_overloaded(self) -> bool:
        """Check whether the vLLM backend currently breaches configured SLO thresholds."""
        cache_usage = self.metrics_collector.gpu_cache_usage
        waiting = self.metrics_collector.waiting_requests

        overloaded = (
            cache_usage >= self.config.max_gpu_cache_usage
            or waiting >= self.config.max_waiting_requests
        )
        if overloaded and not self._was_overloaded:
            logger.warning(
                "Backend overloaded! KV Cache: %.2f (limit %.2f), Waiting: %d (limit %d)",
                cache_usage,
                self.config.max_gpu_cache_usage,
                waiting,
                self.config.max_waiting_requests,
            )
        elif not overloaded and self._was_overloaded:
            logger.info(
                "Backend recovered. KV Cache: %.2f, Waiting: %d",
                cache_usage,
                waiting,
            )
        self._was_overloaded = overloaded
        return overloaded

    async def schedule_request(self, tier: str) -> bool:
        """Admit, queue, or shed a request based on tier and backend load."""
        if tier == "premium":
            return True

        if self.is_overloaded():
            return False

        # Fast path: admit immediately when queue is empty and concurrency permits
        async with self._dispatch_lock:
            if (
                self.standard_queue.empty()
                and self._active_standard_dispatches < self.max_standard_concurrency
            ):
                self._active_standard_dispatches += 1
                return True

        if self.max_queue_size == 0:
            logger.warning("Standard queue disabled (max_standard_queue_size=0). Shedding request.")
            return False

        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        try:
            self.standard_queue.put_nowait(future)
            self._wakeup_event.set()
            logger.info("Standard request queued. Queue size: %d", self.standard_queue.qsize())
        except asyncio.QueueFull:
            logger.warning("Gateway standard queue full. Shedding request.")
            return False

        try:
            admitted = await asyncio.wait_for(future, timeout=self.queue_timeout_seconds)
            return bool(admitted)
        except asyncio.TimeoutError:
            if not future.done():
                future.cancel()
                logger.warning(
                    "Standard request timed out after %.2fs in queue. Shedding.",
                    self.queue_timeout_seconds,
                )
                return False
            # Future resolved to True right as timeout fired — release the reserved slot
            if not future.cancelled() and future.result():
                await self.release_standard()
            return False
        except asyncio.CancelledError:
            if not future.done():
                future.cancel()
            elif not future.cancelled() and future.result():
                await self.release_standard()
            raise

    async def release_standard(self) -> None:
        """Release an active standard-tier concurrency slot and wake the dispatcher."""
        async with self._dispatch_lock:
            self._active_standard_dispatches = max(0, self._active_standard_dispatches - 1)
        self._wakeup_event.set()

    async def _dispatch_loop(self) -> None:
        while self.is_running:
            try:
                if self.standard_queue.empty():
                    self._wakeup_event.clear()
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._wakeup_event.wait(), timeout=0.05)
                    continue

                if self.is_overloaded():
                    await asyncio.sleep(0.05)
                    continue

                dispatched = False
                async with self._dispatch_lock:
                    if self._active_standard_dispatches < self.max_standard_concurrency:
                        try:
                            future = self.standard_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            continue
                        if not future.done():
                            self._active_standard_dispatches += 1
                            future.set_result(True)
                        self.standard_queue.task_done()
                        dispatched = True

                if not dispatched:
                    self._wakeup_event.clear()
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._wakeup_event.wait(), timeout=0.05)

            except asyncio.CancelledError:
                break
            except Exception as exc:  # pragma: no cover - defensive guard
                logger.error("Error in dispatcher loop: %s", exc)
                await asyncio.sleep(0.1)
