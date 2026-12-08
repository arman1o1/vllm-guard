from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

DEFAULT_CONFIG_FILENAME = "config.yaml"


class RateLimitConfig(BaseModel):
    """Token-bucket rate limit configuration for a client tier."""

    rate: int = Field(gt=0, description="Allowed requests per minute.")
    burst: int = Field(gt=0, description="Maximum burst capacity in tokens.")


class GatewayConfig(BaseModel):
    """Top-level configuration for the vLLM-Guard gateway."""

    vllm_backend_url: str = "http://localhost:8000"
    metrics_polling_interval_ms: int = Field(default=100, ge=10)
    max_gpu_cache_usage: float = Field(default=0.80, ge=0.0, le=1.0)
    max_waiting_requests: int = Field(default=5, ge=0)
    max_standard_queue_size: int = Field(default=20, ge=0)
    max_standard_concurrency: int = Field(default=2, ge=1)
    queue_timeout_seconds: float = Field(default=5.0, gt=0.0)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    rate_limits: dict[str, RateLimitConfig] = Field(default_factory=dict)
    api_keys: dict[str, str] = Field(default_factory=dict)

    @field_validator("vllm_backend_url")
    @classmethod
    def _validate_backend_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("vllm_backend_url must start with 'http://' or 'https://'")
        return normalized


def load_config(
    config_path: str | Path | None = None,
    *,
    strict: bool = False,
) -> GatewayConfig:
    """Load and validate GatewayConfig from a YAML file.

    Args:
        config_path: Path to YAML config. If omitted, checks ``VLLM_GUARD_CONFIG``
            and falls back to ``config.yaml``.
        strict: If True, raise ``FileNotFoundError`` when the file does not exist.
    """
    env_path = os.environ.get("VLLM_GUARD_CONFIG")
    raw_path = config_path if config_path is not None else (env_path or DEFAULT_CONFIG_FILENAME)
    path = Path(raw_path)

    if not path.exists():
        root_fallback = Path(__file__).resolve().parent.parent / path
        if not path.is_absolute() and root_fallback.exists():
            path = root_fallback
        elif strict:
            raise FileNotFoundError(f"Configuration file not found: {raw_path}")
        else:
            return GatewayConfig()

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return GatewayConfig()
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(data).__name__}")

    return GatewayConfig(**data)


# Default module-level configuration instance for backward compatibility
config = load_config()
