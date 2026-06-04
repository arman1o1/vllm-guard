# vLLM-Guard: Dynamic Load-Shedding API Gateway for vLLM

vLLM-Guard is an intelligent, high-performance API gateway and reverse proxy designed to sit in front of vLLM serving nodes. By continuously polling vLLM's internal metrics, the gateway dynamically manages traffic flow to prevent backend GPU memory saturation, guarantee Service Level Objectives (SLOs) for premium client tiers, and gracefully shed lower-priority requests during peak traffic bursts.

## Key Features

* **Real-time Telemetry Scraper**: Asynchronously parses vLLM Prometheus metrics (such as active requests, waiting queue size, and GPU KV cache usage factor) at high frequency.
* **Token-Bucket Rate Limiter**: Enforces configurable requests-per-minute (RPM) limits and burst limits per API key.
* **Priority-Based Scheduling & Admission Control**:
  * **Premium Tier**: Enjoys direct, zero-delay dispatch bypassing gateway queues.
  * **Standard Tier**: Automatically queues standard traffic when the backend approaches saturation. It gracefully drops (sheds) requests with HTTP `503 Service Unavailable` if the backend's KV cache usage or waitlist limits are breached.
* **Streaming Proxying with Cancellation Propagation**: Forwards streamed chat completions and detects client disconnects, propagating cancellations upstream to vLLM to instantly release KV cache blocks.
* **Offline Verification Suite**: Includes a mock vLLM server to simulate metrics and token latency, and a concurrent load testing simulator to stress-test policies.

## Project Structure

```
├── gateway/
│   ├── __init__.py
│   ├── config.py             # Type-safe Pydantic configuration loader
│   ├── limiter.py            # Token-bucket rate limiter logic
│   ├── metrics_collector.py  # Asynchronous Prometheus metrics collector
│   ├── proxy.py              # FastAPI reverse proxy application
│   └── scheduler.py          # Priority-based admission controller
├── tests/
│   ├── mock_vllm.py          # Simulated vLLM engine for offline testing
│   └── simulate_load.py      # Client load generator simulating premium and standard tiers
├── config.yaml               # Gateway thresholds and API key credentials
├── requirements.txt          # Python packages
└── .gitignore                # Git exclusions
```

## Setup and Installation

1. Clone this repository to your local machine.
2. Navigate to the project directory:
   ```bash
   cd Projects/vllm-guard
   ```
3. Create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Unix/macOS:
   source .venv/bin/activate
   ```
4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### 1. Configure the Gateway
Define your rate limits, client API keys, and load thresholds in `config.yaml`:
```yaml
vllm_backend_url: "http://localhost:8000"
metrics_polling_interval_ms: 100
max_gpu_cache_usage: 0.80
max_waiting_requests: 5
```

### 2. Start your vLLM Engine
Start your target vLLM serving instance. If you are developing locally or testing offline, you can start the mock vLLM engine:
```bash
python tests/mock_vllm.py
```
This simulated engine runs on `http://127.0.0.1:8000` and generates realistic metrics under load.

### 3. Start the Gateway Proxy
Run the gateway proxy on a separate port (e.g., `8001`):
```bash
python -m uvicorn gateway.proxy:app --host 127.0.0.1 --port 8001
```

## Testing

To simulate client traffic and verify priority-based scheduling, run the simulation script:
```bash
python tests/simulate_load.py
```
The client load generator runs concurrent requests using premium and standard keys, displaying a summary of status codes (200 OK, 429 Rate Limited, 503 Shed) and Time-To-First-Token (TTFT) metrics upon completion.
