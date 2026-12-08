# vLLM-Guard

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/arman1o1/vllm-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/vllm-guard/actions/workflows/ci.yml)

**vLLM-Guard** is a dynamic load-shedding, token-bucket rate-limiting, and priority admission control API gateway built to sit in front of [vLLM](https://github.com/vllm-project/vllm) serving nodes. By continuously scraping vLLM's Prometheus telemetry, it protects GPU KV-cache headroom, preserves Service Level Objectives (SLOs) for premium traffic, and gracefully queues or sheds standard-tier traffic during load spikes.

## Architecture

```mermaid
flowchart LR
    Client["Client (Bearer API Key)"] --> Auth["Constant-Time Auth"]
    Auth --> Limiter["Token-Bucket Limiter (429 + Retry-After)"]
    Limiter --> Scheduler["Priority Scheduler & Bounded Queue (503)"]
    Metrics["Prometheus Scraper (/metrics)"] --> Scheduler
    Scheduler -->|Stream + Cancellation| vLLM["vLLM Backend"]
```

## Key Features

- **Real-Time vLLM Telemetry Scraper**: Asynchronously parses labeled and unlabeled Prometheus metrics (`vllm:kv_cache_usage_perc`, `vllm:gpu_cache_usage_factor`, `vllm:num_requests_waiting`, `vllm:num_requests_running`) including float and scientific-notation gauges, while tracking scrape health.
- **Monotonic Token-Bucket Rate Limiter**: Enforces per-API-key RPM and burst limits using a monotonic clock and returns standard `Retry-After` headers on `429 Too Many Requests`.
- **Priority Admission Control & Bounded Queueing**:
  - **Premium tier**: Bypasses gateway queues and overload shedding to go directly to vLLM.
  - **Standard tier**: Enforces configurable concurrency (`max_standard_concurrency`), bounded FIFO queueing (`max_standard_queue_size`), wait timeouts (`queue_timeout_seconds`), and immediate `503 Service Unavailable` shedding when KV cache or waiting-request thresholds are breached.
- **Stream-Aware Concurrency & Cancellation Propagation**: Holds standard-tier concurrency slots until the SSE stream completes (or fails/cancels) and closes upstream requests immediately on client disconnect.
- **Gateway Observability**: Exposes `/guard/health` (scraper status, overload state, queue depth, active standard slots) and `/guard/stats` (admission, 401, 429, 503, and 502 counters) alongside passthrough `/health`, `/metrics`, and `/v1/models` routes.

## Project Structure

```text
vllm-guard/
├── .github/workflows/ci.yml     # CI: ruff, mypy, pytest (Python 3.10–3.12)
├── gateway/
│   ├── __init__.py              # Package exports & version
│   ├── cli.py                   # `vllm-guard` CLI (`serve`, `check-config`)
│   ├── config.py                # Validated Pydantic configuration loader
│   ├── limiter.py               # Monotonic token-bucket rate limiter
│   ├── metrics_collector.py     # Async Prometheus metrics scraper
│   ├── proxy.py                 # FastAPI `create_app()` factory & proxy
│   └── scheduler.py             # Priority admission controller & queue
├── tests/
│   ├── mock_vllm.py             # Standalone simulated vLLM server
│   ├── simulate_load.py         # Concurrent premium/standard load generator
│   └── test_*.py                # Unit & ASGI integration test suite
├── config.yaml                  # Gateway thresholds, rate limits, API keys
├── LICENSE                      # MIT License
└── pyproject.toml               # Build manifest, CLI script, tool configs
```

## Installation

```bash
git clone https://github.com/arman1o1/vllm-guard.git
cd vllm-guard

# With uv (recommended)
uv venv
uv pip install -e ".[dev]"

# Or with pip
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Configuration

Edit `config.yaml` (or point `VLLM_GUARD_CONFIG` to a custom file):

```yaml
vllm_backend_url: "http://localhost:8000"
metrics_polling_interval_ms: 100

max_gpu_cache_usage: 0.80
max_waiting_requests: 5

max_standard_queue_size: 20
max_standard_concurrency: 2
queue_timeout_seconds: 5.0
request_timeout_seconds: 60.0

rate_limits:
  premium:
    rate: 300
    burst: 20
  standard:
    rate: 600
    burst: 50

api_keys:
  "sk-premium-token-999": "premium"
  "sk-standard-token-111": "standard"
```

Validate your configuration at any time:

```bash
vllm-guard check-config --config config.yaml
```

## Usage

### 1. Start vLLM (or the Offline Mock Engine)

```bash
python tests/mock_vllm.py
```

### 2. Start vLLM-Guard

```bash
vllm-guard serve --config config.yaml --host 127.0.0.1 --port 8001
```

You can also run the default ASGI app directly via Uvicorn:

```bash
python -m uvicorn gateway.proxy:app --host 127.0.0.1 --port 8001
```

### 3. Inspect Gateway Health & Stats

```bash
curl http://127.0.0.1:8001/guard/health
curl http://127.0.0.1:8001/guard/stats
```

## Testing & Verification

Run the automated unit and ASGI integration test suite (no GPU or live vLLM server required):

```bash
pytest -v
ruff check .
ruff format --check .
mypy gateway tests
```

To run the end-to-end load simulation against a running mock vLLM + gateway pair:

```bash
python tests/simulate_load.py
```

## License

MIT — see [LICENSE](LICENSE).
