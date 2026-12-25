"""Usage statistics, health check, and Prometheus metrics routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from sqlalchemy import func, select, text

from pngc import __version__
from pngc.api.deps import get_container, require_api_key
from pngc.engine.entropy import has_native_zopfli
from pngc.engine.pipeline import PRESETS
from pngc.logging_metrics import render_prometheus_metrics
from pngc.mcp.server import detect_delivery_codecs
from pngc.security.api_keys import AuthenticatedKey
from pngc.security.rate_limit import current_month_bucket, quota_warning_level
from pngc.storage.models import UsageRecord

try:
    import oxipng as _pyoxipng  # type: ignore[import-not-found]
except ImportError:
    _pyoxipng = None

try:
    import imagequant as _imagequant  # type: ignore[import-not-found]
except ImportError:
    _imagequant = None

router = APIRouter(tags=["observability"])


@router.get("/v1/usage", summary="Get per-key usage and quota statistics")
def get_usage(
    request: Request,
    principal: AuthenticatedKey = require_api_key("read-usage"),
) -> dict[str, Any]:
    container = get_container(request)
    month = current_month_bucket()
    with container.db.session() as db:
        month_row = db.execute(
            select(
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.bytes_in), 0),
                func.coalesce(func.sum(UsageRecord.bytes_out), 0),
                func.coalesce(func.sum(UsageRecord.savings_bytes), 0),
            ).where(UsageRecord.key_id == principal.id, UsageRecord.month_bucket == month)
        ).one()

        all_row = db.execute(
            select(
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.bytes_in), 0),
                func.coalesce(func.sum(UsageRecord.bytes_out), 0),
                func.coalesce(func.sum(UsageRecord.savings_bytes), 0),
            ).where(UsageRecord.key_id == principal.id)
        ).one()

    m_req, m_in, m_out, m_sav = map(int, month_row)
    a_req, a_in, a_out, a_sav = map(int, all_row)
    avg_savings = round((a_sav / a_in) * 100.0, 2) if a_in > 0 else 0.0
    req_pct = (m_req / principal.monthly_quota_requests * 100.0) if principal.monthly_quota_requests > 0 else 100.0
    byte_pct = (m_in / principal.monthly_quota_bytes * 100.0) if principal.monthly_quota_bytes > 0 else 100.0
    used_pct = round(max(req_pct, byte_pct), 2)

    return {
        "key_id": principal.id,
        "key_prefix": principal.key_prefix,
        "plan": principal.plan,
        "month": month,
        "current_month": {
            "requests": m_req,
            "bytes_in": m_in,
            "bytes_out": m_out,
            "savings_bytes": m_sav,
            "quota_requests": principal.monthly_quota_requests,
            "quota_bytes": principal.monthly_quota_bytes,
            "remaining_requests": max(0, principal.monthly_quota_requests - m_req),
            "remaining_bytes": max(0, principal.monthly_quota_bytes - m_in),
            "used_percent": used_pct,
            "quota_warning": quota_warning_level(used_pct),
        },
        "all_time": {
            "requests": a_req,
            "bytes_in": a_in,
            "bytes_out": a_out,
            "savings_bytes": a_sav,
            "average_savings_percent": avg_savings,
        },
    }


@router.get("/v1/health", summary="Service health and backend readiness check")
def health_check(request: Request) -> dict[str, Any]:
    container = get_container(request)
    db_ok = False
    try:
        with container.db.session() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    redis_ok: str = "disabled"
    if container.redis_client is not None:
        try:
            container.redis_client.ping()  # type: ignore[attr-defined]
            redis_ok = "ok"
        except Exception:
            redis_ok = "error"

    return {
        "status": "ok" if db_ok and redis_ok != "error" else "degraded",
        "version": __version__,
        "database": "ok" if db_ok else "error",
        "redis": redis_ok,
        "native_accelerators": {
            "oxipng": _pyoxipng is not None,
            "zopfli": has_native_zopfli(),
            "imagequant": _imagequant is not None,
        },
        "delivery_codecs": detect_delivery_codecs(),
        "license_policy": {
            "core_engine": "deterministic-no-generative-ai",
            "bundled_ai_weights": False,
        },
        "presets": {
            name: {
                "mode": cfg.default_mode,
                "filter_effort": cfg.filter_effort,
                "zopfli_iterations": cfg.zopfli_iterations,
                "quality_target": cfg.default_quality_target,
                "preserves_all_metadata": name == "forensic",
            }
            for name, cfg in PRESETS.items()
        },
    }


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    payload, ctype = render_prometheus_metrics()
    return Response(content=payload, media_type=ctype)
