"""Structured JSON logging and Prometheus metrics definitions."""

from __future__ import annotations

import logging
import sys
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pythonjsonlogger.json import JsonFormatter


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured JSON logging on root and pngc loggers without image payloads."""
    logger = logging.getLogger("pngc")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s",
            rename_fields={"asctime": "timestamp", "levelname": "level"},
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Emit a structured log line with explicit extra fields."""
    logger.log(level, event, extra=fields)


# Prometheus Metrics
REQUESTS_TOTAL = Counter(
    "pngc_http_requests_total",
    "Total HTTP requests handled by the API",
    ["method", "endpoint", "status"],
)

COMPRESSION_JOBS_TOTAL = Counter(
    "pngc_compression_jobs_total",
    "Total compression operations completed",
    ["mode", "preset", "outcome"],
)

COMPRESSION_BYTES_IN = Counter(
    "pngc_compression_bytes_in_total",
    "Total input PNG bytes processed",
    ["mode"],
)

COMPRESSION_BYTES_OUT = Counter(
    "pngc_compression_bytes_out_total",
    "Total output PNG bytes produced",
    ["mode"],
)

COMPRESSION_DURATION_SECONDS = Histogram(
    "pngc_compression_duration_seconds",
    "Time spent compressing PNGs",
    ["mode", "preset"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "pngc_rate_limit_rejections_total",
    "Requests rejected due to rate limit or quota",
    ["reason"],
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return encoded Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
