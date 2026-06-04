import asyncio
import logging
from typing import Dict, Optional
from gateway.config import config
from gateway.metrics_collector import MetricsCollector

logger = logging.getLogger("vllm-guard.scheduler")

class GatewayScheduler:
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.max_queue_size = 20
        self.standard_queue = asyncio.Queue(maxsize=self.max_queue_size)
        self.is_running = False
        self._dispatcher_task: Optional[asyncio.Task] = None
        self._active_standard_dispatches = 0
        self._dispatch_lock = asyncio.Lock()

    async def start(self):
        if self.is_running:
            return
        self.is_running = True
        self._dispatcher_task = asyncio.create_task(self._dispatch_loop())
        logger.info("Scheduler dispatcher loop started.")

    async def stop(self):
        self.is_running = False
        if self._dispatcher_task:
            self._dispatcher_task.cancel()
            try:
                await self._dispatcher_task
            except asyncio.CancelledError:
                pass
        logger.info("Scheduler dispatcher loop stopped.")

    def is_overloaded(self) -> bool:
        """Checks if the vLLM backend is currently overloaded based on metrics."""
        cache_usage = self.metrics_collector.gpu_cache_usage
        waiting = self.metrics_collector.waiting_requests
        
        overloaded = (
            cache_usage >= config.max_gpu_cache_usage or
            waiting >= config.max_waiting_requests
        )
        if overloaded:
            logger.warning(
                f"Backend Overloaded! KV Cache: {cache_usage:.2f} >= {config.max_gpu_cache_usage}, "
                f"Waiting: {waiting} >= {config.max_waiting_requests}"
            )
        return overloaded

    async def schedule_request(self, tier: str) -> bool:
        """
        Admit, queue, or reject (shed) a request based on tier and backend load.
        Returns True if admitted, or raises Exception/returns False if shed.
        """
        if tier == "premium":
            # Premium requests bypass all gateway queues and go straight to vLLM
            return True

        # Standard tier logic
        if self.is_overloaded():
            # Backend is already overloaded, shed standard traffic immediately
            return False

        # If there are items in the queue, standard requests must wait in line
        if not self.standard_queue.empty() or self._active_standard_dispatches > 2:
            # Try to enqueue
            try:
                # Create a future/event to block the request until it is dispatched
                future = asyncio.get_running_loop().create_future()
                self.standard_queue.put_nowait(future)
                logger.info(f"Standard request queued. Queue size: {self.standard_queue.qsize()}")
                
                # Await dispatch signal
                await future
                return True
            except asyncio.QueueFull:
                logger.warning("Gateway Standard Queue full. Shedding request.")
                return False
        
        # If queue is empty and backend is healthy, dispatch immediately
        async with self._dispatch_lock:
            self._active_standard_dispatches += 1
        return True

    def release_standard(self):
        """Called when a standard request finishes to update active concurrency counts."""
        async def dec():
            async with self._dispatch_lock:
                self._active_standard_dispatches = max(0, self._active_standard_dispatches - 1)
        asyncio.create_task(dec())

    async def _dispatch_loop(self):
        while self.is_running:
            try:
                # Wait for a queued request if queue is not empty
                if self.standard_queue.empty():
                    await asyncio.sleep(0.05)
                    continue

                # If backend is overloaded, we wait and do not dispatch standard requests
                if self.is_overloaded():
                    await asyncio.sleep(0.1)
                    continue

                # Dispatch next request in queue
                future = await self.standard_queue.get()
                if not future.done():
                    async with self._dispatch_lock:
                        self._active_standard_dispatches += 1
                    future.set_result(True)
                self.standard_queue.task_done()
                
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Error in dispatcher loop: {exc}")
                await asyncio.sleep(0.1)
