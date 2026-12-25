"""FastAPI application factory, middleware, HTTPS-only docs guard, and web UI mount."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from pngc.api.deps import AppStateContainer
from pngc.api.routes_admin import router as admin_router
from pngc.api.routes_compress import router as compress_router
from pngc.api.routes_usage import router as usage_router
from pngc.config import Settings, get_settings
from pngc.logging_metrics import REQUESTS_TOTAL, configure_logging, log_event
from pngc.queue.worker import JobDispatcher
from pngc.security.rate_limit import InMemoryRateLimiter, RedisRateLimiter
from pngc.storage.blob_store import BlobStore, LocalDiskBlobStore, S3BlobStore
from pngc.storage.db import Database

logger = configure_logging()

_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI PNG compression service."""
    cfg = settings or get_settings()

    db = Database(cfg.database_url)
    db.init_schema()

    if cfg.storage_backend == "s3":
        blob_store: BlobStore = S3BlobStore(
            bucket=cfg.s3_bucket,
            endpoint_url=cfg.s3_endpoint_url,
            access_key=cfg.s3_access_key,
            secret_key=cfg.s3_secret_key,
            region=cfg.s3_region,
        )
    else:
        blob_store = LocalDiskBlobStore(cfg.local_storage_dir)

    redis_client = None
    if cfg.redis_url:
        import redis  # type: ignore[import-not-found]

        redis_client = redis.Redis.from_url(cfg.redis_url, decode_responses=False)
        rate_limiter = RedisRateLimiter(redis_client)
    else:
        rate_limiter = InMemoryRateLimiter()

    dispatcher = JobDispatcher(
        db=db,
        blob_store=blob_store,
        settings=cfg,
        redis_client=redis_client,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        dispatcher.shutdown()

    app = FastAPI(
        title="PNGC Compression Service",
        version="0.1.0",
        description="Production-grade lossless and SSIM-bounded perceptual lossy PNG compression API.",
        lifespan=lifespan,
    )
    app.state.container = AppStateContainer(
        settings=cfg,
        db=db,
        blob_store=blob_store,
        rate_limiter=rate_limiter,
        dispatcher=dispatcher,
        redis_client=redis_client,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "X-API-Key", "X-Admin-Secret", "Content-Type", "If-None-Match"],
        expose_headers=[
            "X-Original-Size",
            "X-Compressed-Size",
            "X-Savings-Percent",
            "X-Compression-Mode",
            "X-Quality-Score",
            "X-Processing-Ms",
            "X-Bit-Exact",
            "X-Returned-Original",
            "X-Input-SHA256",
            "X-Output-SHA256",
            "X-Pixel-SHA256",
            "X-Audit-Receipt-Url",
            "X-Quota-Remaining-Requests",
            "X-Quota-Remaining-Bytes",
            "X-Quota-Used-Percent",
            "X-Quota-Warning",
            "ETag",
            "Cache-Control",
            "Vary",
            "X-Master-Format",
            "X-Delivery-Format",
            "Retry-After",
        ],
    )

    @app.middleware("http")
    async def security_and_metrics_middleware(request: Request, call_next) -> Response:
        # 1. HTTPS-only OpenAPI docs enforcement when enabled
        if cfg.require_https_docs and request.url.path in _DOCS_PATHS:
            proto = (
                request.headers.get("x-forwarded-proto", "")
                if cfg.trust_proxy_headers
                else ""
            ).lower()
            is_https = request.url.scheme == "https" or proto == "https"
            if not is_https:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "API documentation is restricted to HTTPS connections"},
                )

        # 2. Request Content-Length guard (allow multipart overhead for batch)
        max_req_bytes = cfg.max_file_bytes * (cfg.max_batch_files + 1) + 1024 * 1024
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_req_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds maximum allowed size"},
                    )
            except ValueError:
                pass

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(response.status_code),
        ).inc()
        log_event(
            logger,
            logging.INFO,
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(elapsed_ms, 2),
        )
        return response

    app.include_router(compress_router)
    app.include_router(usage_router)
    app.include_router(admin_router)

    web_index = Path(__file__).resolve().parent.parent / "web" / "index.html"

    @app.get("/", include_in_schema=False)
    def serve_web_ui() -> Response:
        if web_index.exists():
            return HTMLResponse(web_index.read_text(encoding="utf-8"))
        return JSONResponse({"service": "pngc", "docs": "/docs", "health": "/v1/health"})

    return app


app = create_app()
