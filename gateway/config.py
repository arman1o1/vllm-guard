import os
import yaml
from typing import Dict
from pydantic import BaseModel, Field

class RateLimitConfig(BaseModel):
    rate: int  # requests per minute
    burst: int

class GatewayConfig(BaseModel):
    vllm_backend_url: str = "http://localhost:8000"
    metrics_polling_interval_ms: int = 100
    max_gpu_cache_usage: float = 0.80
    max_waiting_requests: int = 5
    rate_limits: Dict[str, RateLimitConfig] = Field(default_factory=dict)
    api_keys: Dict[str, str] = Field(default_factory=dict)

def load_config(config_path: str = "config.yaml") -> GatewayConfig:
    if not os.path.exists(config_path):
        # Fallback to absolute/relative check in project root
        root_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), config_path)
        if os.path.exists(root_path):
            config_path = root_path
        else:
            return GatewayConfig()
            
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)
        return GatewayConfig(**data)

# Global configuration instance
config = load_config()
