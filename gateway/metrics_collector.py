import asyncio
import logging
import re
import httpx
from typing import Optional

logger = logging.getLogger("vllm-guard.metrics")

class MetricsCollector:
    def __init__(self, backend_url: str, polling_interval_ms: int):
        self.backend_url = backend_url.rstrip("/")
        self.polling_interval = polling_interval_ms / 1000.0
        self.client: Optional[httpx.AsyncClient] = None
        self.is_running = False
        self._task: Optional[asyncio.Task] = None
        
        # Latest parsed values
        self.gpu_cache_usage: float = 0.0
        self.waiting_requests: int = 0
        self.running_requests: int = 0
        
        # Regex patterns to support both old (colon-separated) and new (underscore-separated) vLLM metrics
        self.gpu_pattern = re.compile(r'(?:vllm:gpu_cache_usage_factor|vllm_gpu_cache_usage_factor)\s+([0-9.]+)')
        self.waiting_pattern = re.compile(r'(?:vllm:num_requests_waiting|vllm_num_requests_waiting)\s+(\d+)')
        self.running_pattern = re.compile(r'(?:vllm:num_requests_running|vllm_num_requests_running)\s+(\d+)')

    async def start(self):
        if self.is_running:
            return
        self.client = httpx.AsyncClient()
        self.is_running = True
        self._task = asyncio.create_task(self._poll_loop())
        logger.info("Metrics collector started.")

    async def stop(self):
        self.is_running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self.client:
            await self.client.aclose()
            self.client = None
        logger.info("Metrics collector stopped.")

    async def _poll_loop(self):
        while self.is_running:
            try:
                response = await self.client.get(f"{self.backend_url}/metrics", timeout=0.5)
                if response.status_code == 200:
                    self._parse_metrics(response.text)
                else:
                    logger.warning(f"Failed to fetch metrics: HTTP {response.status_code}")
            except httpx.RequestError as exc:
                logger.warning(f"Error fetching metrics from {self.backend_url}: {exc}")
            except Exception as exc:
                logger.error(f"Unexpected error in metrics collector: {exc}")
                
            await asyncio.sleep(self.polling_interval)

    def _parse_metrics(self, text: str):
        # Scan line by line or search full text for patterns
        gpu_match = self.gpu_pattern.search(text)
        waiting_match = self.waiting_pattern.search(text)
        running_match = self.running_pattern.search(text)
        
        if gpu_match:
            self.gpu_cache_usage = float(gpu_match.group(1))
        if waiting_match:
            self.waiting_requests = int(waiting_match.group(1))
        if running_match:
            self.running_requests = int(running_match.group(1))
            
        logger.debug(
            f"Metrics updated - Running: {self.running_requests}, "
            f"Waiting: {self.waiting_requests}, KV Cache: {self.gpu_cache_usage:.2f}"
        )
