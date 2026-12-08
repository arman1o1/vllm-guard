from __future__ import annotations

import httpx
import pytest

from gateway.metrics_collector import MetricsCollector


def test_parse_legacy_underscore_and_colon_metrics() -> None:
    mc = MetricsCollector("http://localhost:8000", 100)
    mc._parse_metrics(
        "# HELP vllm_gpu_cache_usage_factor GPU cache\n"
        "vllm_gpu_cache_usage_factor 0.42\n"
        "vllm_num_requests_waiting 3\n"
        "vllm_num_requests_running 5\n"
    )
    assert mc.gpu_cache_usage == pytest.approx(0.42)
    assert mc.waiting_requests == 3
    assert mc.running_requests == 5


def test_parse_labeled_and_float_prometheus_metrics() -> None:
    mc = MetricsCollector("http://localhost:8000", 100)
    payload = (
        "# HELP vllm:kv_cache_usage_perc KV-cache usage\n"
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B"} 0.875\n'
        'vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen2.5-7B"} 1.2e+01\n'
        'vllm:num_requests_running{engine="0",model_name="Qwen/Qwen2.5-7B"} 4.0\n'
    )
    mc._parse_metrics(payload)
    assert mc.gpu_cache_usage == pytest.approx(0.875)
    assert mc.waiting_requests == 12
    assert mc.running_requests == 4


def test_comment_lines_are_ignored() -> None:
    mc = MetricsCollector("http://localhost:8000", 100)
    mc._parse_metrics("# vllm_gpu_cache_usage_factor 0.99\n# vllm_num_requests_waiting 99\n")
    assert mc.gpu_cache_usage == 0.0
    assert mc.waiting_requests == 0


async def test_scrape_once_updates_health_and_error_counts() -> None:
    responses = [
        httpx.Response(
            200,
            text='vllm:gpu_cache_usage_factor{model="q"} 0.65\nvllm:num_requests_waiting 2.0\n',
        ),
        httpx.Response(503, text="unavailable"),
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        mc = MetricsCollector("http://vllm.test/", 100, client=client)
        assert await mc.scrape_once() is True
        snap = mc.snapshot()
        assert snap.last_scrape_ok is True
        assert snap.last_scrape_monotonic is not None
        assert snap.gpu_cache_usage == pytest.approx(0.65)
        assert snap.waiting_requests == 2
        assert snap.scrape_errors == 0

        assert await mc.scrape_once() is False
        snap2 = mc.snapshot()
        assert snap2.last_scrape_ok is False
        assert snap2.scrape_errors == 1
