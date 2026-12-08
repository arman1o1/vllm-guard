from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.config import GatewayConfig, RateLimitConfig, load_config


def test_load_default_repo_config() -> None:
    cfg = load_config("config.yaml", strict=True)
    assert cfg.vllm_backend_url == "http://localhost:8000"
    assert cfg.max_gpu_cache_usage == pytest.approx(0.80)
    assert cfg.max_waiting_requests == 5
    assert "premium" in cfg.rate_limits
    assert "standard" in cfg.rate_limits


def test_load_empty_yaml_returns_defaults(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("# comment only\n", encoding="utf-8")

    cfg = load_config(empty_file, strict=True)
    assert isinstance(cfg, GatewayConfig)
    assert cfg.vllm_backend_url == "http://localhost:8000"


def test_load_non_mapping_yaml_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "list.yaml"
    bad_file.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a YAML mapping"):
        load_config(bad_file, strict=True)


def test_load_missing_file_strict_vs_non_strict(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    assert isinstance(load_config(missing, strict=False), GatewayConfig)
    with pytest.raises(FileNotFoundError):
        load_config(missing, strict=True)


def test_env_var_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text('vllm_backend_url: "https://vllm.internal:9000/"\n', encoding="utf-8")
    monkeypatch.setenv("VLLM_GUARD_CONFIG", str(custom))

    cfg = load_config(strict=True)
    assert cfg.vllm_backend_url == "https://vllm.internal:9000"


def test_validation_bounds() -> None:
    with pytest.raises(ValidationError):
        GatewayConfig(vllm_backend_url="ftp://localhost:8000")
    with pytest.raises(ValidationError):
        GatewayConfig(max_gpu_cache_usage=1.5)
    with pytest.raises(ValidationError):
        RateLimitConfig(rate=0, burst=5)
    with pytest.raises(ValidationError):
        RateLimitConfig(rate=60, burst=0)
