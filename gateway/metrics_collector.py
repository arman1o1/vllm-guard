from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger("vllm-guard.metrics")

_NUMBER_RE = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
_LABELS_RE = r"(?:\{[^}]*\})?"

_GPU_CACHE_PATTERN = re.compile(
    rf"^(?:vllm:gpu_cache_usage_factor|vllm_gpu_cache_usage_factor"
    rf"|vllm:gpu_cache_usage_perc|vllm_gpu_cache_usage_perc"
    rf"|vllm:kv_cache_usage_perc|vllm_kv_cache_usage_perc){_LABELS_RE}\s+{_NUMBER_RE}",
    re.MULTILINE,
)
_WAITING_PATTERN = re.compile(
    rf"^(?:vllm:num_requests_waiting|vllm_num_requests_waiting){_LABELS_RE}\s+{_NUMBER_RE}",
    re.MULTILINE,
)
_RUNNING_PATTERN = re.compile(
    rf"^(?:vllm:num_requests_running|vllm_num_requests_running){_LABELS_RE}\s+{_NUMBER_RE}",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    """Point-in-time view of scraped vLLM telemetry."""

    gpu_cache_usage: float
    waiting_requests: int
    running_requests: int
    last_scrape_ok: bool
    last_scrape_monotonic: float | None
    scrape_errors: int


class MetricsCollector:
    """Asynchronous Prometheus metrics scraper for a vLLM backend."""

    def __init__(
        self,
        backend_url: str,
        polling_interval_ms: int,
        *,
        client: httpx.AsyncClient | None = None,
        request_timeout: float = 0.5,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.polling_interval = polling_interval_ms / 1000.0
        self.request_timeout = request_timeout
        self.client: httpx.AsyncClient | None = client
        self._owns_client = client is None
        self.is_running = False
        self._task: asyncio.Task[None] | None = None

        # Latest parsed values
        self.gpu_cache_usage: float = 0.0
        self.waiting_requests: int = 0
        self.running_requests: int = 0
        self.last_scrape_ok: bool = False
        self.last_scrape_monotonic: float | None = None
        self.scrape_errors: int = 0

    def snapshot(self) -> MetricsSnapshot:
        """Return an immutable snapshot of the current telemetry state."""
        return MetricsSnapshot(
            gpu_cache_usage=self.gpu_cache_usage,
            waiting_requests=self.waiting_requests,
            running_requests=self.running_requests,
            last_scrape_ok=self.last_scrape_ok,
            last_scrape_monotonic=self.last_scrape_monotonic,
            scrape_errors=self.scrape_errors,
        )

    async def start(self) -> None:
        if self.is_running:
            return
        if self.client is None:
            self.client = httpx.AsyncClient()
            self._owns_client = True
        self.is_running = True
        self._task = asyncio.create_task(self._poll_loop())
        logger.info("Metrics collector started.")

    async def stop(self) -> None:
        self.is_running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self.client is not None and self._owns_client:
            await self.client.aclose()
            self.client = None
        logger.info("Metrics collector stopped.")

    async def scrape_once(self) -> bool:
        """Perform a single Prometheus scrape and update stored gauges."""
        if self.client is None:
            return False
        try:
            response = await self.client.get(
                f"{self.backend_url}/metrics",
                timeout=self.request_timeout,
            )
            if response.status_code == 200:
                self._parse_metrics(response.text)
                self.last_scrape_ok = True
                self.last_scrape_monotonic = time.monotonic()
                return True
            self.last_scrape_ok = False
            self.scrape_errors += 1
            logger.warning("Failed to fetch metrics: HTTP %d", response.status_code)
            return False
        except httpx.RequestError as exc:
            self.last_scrape_ok = False
            self.scrape_errors += 1
            logger.warning("Error fetching metrics from %s: %s", self.backend_url, exc)
            return False
        except Exception as exc:  # pragma: no cover - defensive guard
            self.last_scrape_ok = False
            self.scrape_errors += 1
            logger.error("Unexpected error in metrics collector: %s", exc)
            return False

    async def _poll_loop(self) -> None:
        while self.is_running:
            await self.scrape_once()
            await asyncio.sleep(self.polling_interval)

    def _parse_metrics(self, text: str) -> None:
        gpu_match = _GPU_CACHE_PATTERN.search(text)
        waiting_match = _WAITING_PATTERN.search(text)
        running_match = _RUNNING_PATTERN.search(text)

        if gpu_match:
            self.gpu_cache_usage = float(gpu_match.group(1))
        if waiting_match:
            self.waiting_requests = int(round(float(waiting_match.group(1))))
        if running_match:
            self.running_requests = int(round(float(running_match.group(1))))

        logger.debug(
            "Metrics updated - Running: %d, Waiting: %d, KV Cache: %.2f",
            self.running_requests,
            self.waiting_requests,
            self.gpu_cache_usage,
        )
