import asyncio
import logging
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import StreamingResponse
from gateway.config import config
from gateway.metrics_collector import MetricsCollector
from gateway.limiter import TokenBucketLimiter
from gateway.scheduler import GatewayScheduler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("vllm-guard.proxy")

# Initialize shared components
metrics_collector = MetricsCollector(
    backend_url=config.vllm_backend_url,
    polling_interval_ms=config.metrics_polling_interval_ms
)
scheduler = GatewayScheduler(metrics_collector=metrics_collector)
limiter = TokenBucketLimiter()

# Shared HTTP client for proxying requests (initialized in lifespan)
httpx_client: httpx.AsyncClient = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global httpx_client
    # Startup
    logger.info("Initializing vLLM-Guard Gateway...")
    httpx_client = httpx.AsyncClient(base_url=config.vllm_backend_url, timeout=60.0)
    await metrics_collector.start()
    await scheduler.start()
    yield
    # Shutdown
    logger.info("Shutting down vLLM-Guard Gateway...")
    await scheduler.stop()
    await metrics_collector.stop()
    await httpx_client.aclose()

app = FastAPI(
    title="vLLM-Guard API Gateway",
    description="Dynamic load-shedding and prioritization proxy for vLLM",
    version="1.0.0",
    lifespan=lifespan
)

def authenticate_and_get_tier(request: Request) -> str:
    """Authenticates the request via Bearer token and returns the corresponding tier."""
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.lower().startswith("bearer "):
        logger.warning("Missing or invalid Authorization header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token"
        )
        
    api_key = auth_header[7:].strip()
    if api_key not in config.api_keys:
        logger.warning(f"Unauthorized API key: {api_key}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )
        
    return config.api_keys[api_key]

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy_request(request: Request, path: str):
    """Catch-all proxy endpoint that applies rate limiting and priority scheduling."""
    # 1. Skip scheduling rules for health / metrics endpoints
    if path in ["health", "metrics", "v1/models"]:
        return await _forward_request(request, path)

    # 2. Authenticate client and extract tier
    tier = authenticate_and_get_tier(request)
    auth_header = request.headers.get("Authorization", "")
    api_key = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""

    # 3. Rate limiting (Token Bucket)
    allowed = await limiter.acquire(api_key, tier)
    if not allowed:
        logger.warning(f"Rate limit exceeded for client ({tier}) with key {api_key[:12]}...")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later."
        )

    # 4. Admission Control & Priority Scheduling
    admitted = await scheduler.schedule_request(tier)
    if not admitted:
        logger.warning(f"Load shedding: Request rejected for standard tier ({api_key[:12]}...)")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server is temporarily overloaded. Please retry shortly."
        )

    # 5. Forward request to vLLM backend
    try:
        response = await _forward_request(request, path)
        return response
    finally:
        # If standard request, release its reservation space in the queue
        if tier == "standard":
            scheduler.release_standard()

async def _forward_request(request: Request, path: str):
    """Forwards incoming HTTP request to vLLM and streams response back to client."""
    url = f"{config.vllm_backend_url}/{path}"
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ["host", "authorization", "content-length"]
    }
    content = await request.body()
    
    # Setup request object
    req = httpx_client.build_request(
        method=request.method,
        url=url,
        headers=headers,
        params=request.query_params,
        content=content
    )

    try:
        # Send streaming request to backend
        resp = await httpx_client.send(req, stream=True)
        
        # Propagate response headers (excluding standard hop-by-hop headers)
        response_headers = {
            k: v for k, v in resp.headers.items()
            if k.lower() not in ["content-length", "transfer-encoding", "connection"]
        }
        
        # Handle streaming response
        async def stream_generator():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            except asyncio.CancelledError:
                logger.info(f"Client disconnected. Cancelling upstream request to {url}")
                # Propagate cancellation to upstream by closing the response
                await resp.aclose()
                raise
            except Exception as e:
                logger.error(f"Error streaming response from backend: {e}")
                raise
            finally:
                await resp.aclose()

        return StreamingResponse(
            stream_generator(),
            status_code=resp.status_code,
            headers=response_headers,
            media_type=resp.headers.get("content-type")
        )
    except httpx.RequestError as e:
        logger.error(f"Failed to forward request to vLLM: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to connect to backend vLLM server"
        )
