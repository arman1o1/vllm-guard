from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import uvicorn

from gateway import __version__
from gateway.config import load_config
from gateway.proxy import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-guard",
        description="Dynamic load-shedding and priority admission control gateway for vLLM.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Start the vLLM-Guard API gateway.")
    serve_parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Bind port (default: 8001).",
    )
    serve_parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
        help="Logging level (default: info).",
    )

    check_parser = subparsers.add_parser(
        "check-config",
        help="Validate a YAML configuration file and print a summary.",
    )
    check_parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-config":
        cfg = load_config(args.config, strict=True)
        print(
            f"Config valid: backend={cfg.vllm_backend_url} "
            f"max_gpu_cache={cfg.max_gpu_cache_usage:.2f} "
            f"max_waiting={cfg.max_waiting_requests} "
            f"tiers={sorted(cfg.rate_limits.keys())} "
            f"api_keys={len(cfg.api_keys)}"
        )
        return 0

    if args.command == "serve":
        logging.basicConfig(
            level=getattr(logging, args.log_level.upper()),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        cfg = load_config(args.config, strict=True)
        application = create_app(cfg)
        uvicorn.run(
            application,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
