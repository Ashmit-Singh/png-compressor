"""Compression, batch, and job endpoints (/v1/compress, /v1/compress/batch, /v1/jobs/*)."""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from pngc.api.deps import get_container, require_api_key
from pngc.engine.pipeline import PRESETS, CompressionOptions, compress_png
from pngc.engine.png_chunks import KeepMetadataMode
from pngc.engine.validator import PNGValidationError
from pngc.engine.workflow import WorkflowError, run_workflow
from pngc.logging_metrics import (
    COMPRESSION_BYTES_IN,
    COMPRESSION_BYTES_OUT,
    COMPRESSION_DURATION_SECONDS,
    COMPRESSION_JOBS_TOTAL,
)
from pngc.queue.worker import BatchItemInput
from pngc.security.api_keys import AuthenticatedKey
from pngc.security.rate_limit import (
    check_monthly_quota,
    current_month_bucket,
    get_monthly_quota_status,
    seconds_until_next_month,
)
from pngc.security.ssrf import SSRFBlockedError, fetch_url_safely
from pngc.storage.models import JobRecord, UsageRecord, utcnow

router = APIRouter(prefix="/v1", tags=["compression"])


class CompressJSONRequest(BaseModel):
    """JSON payload for compressing a remote PNG image URL."""

    url: str | None = Field(default=None, description="Public HTTP(S) URL of PNG image")
    image_url: str | None = Field(default=None, description="Alias for url")
    mode: Literal["lossless", "lossy"] | None = None
    preset: Literal[
        "fast",
        "balanced",
        "max",
        "forensic",
        "lossy-high",
        "lossy-balanced",
        "lossy-aggressive",
    ] = "balanced"
    quality_target: float | None = Field(default=None, ge=0.5, le=1.0)
    keep_metadata: Literal["none", "color", "all"] | bool = "none"
    keep_color_chunks: bool = False
    max_colors: int = Field(default=256, ge=2, le=256)
    dithering: float | None = Field(default=None, ge=0.0, le=1.0)
    keep_interlaced: bool = False
    audit: bool = False
    output: Literal["binary", "url"] = "binary"


class CompressURLResponse(BaseModel):
    """Metadata returned when output='url'."""

    original_size: int
    compressed_size: int
    savings_percent: float
    mode: str
    preset: str
    quality_score: float
    dssim: float
    bit_exact: bool
    returned_original: bool
    processing_ms: float
    width: int
    height: int
    download_url: str
    direct_download_url: str | None = None
    expires_in_seconds: int
    audit_url: str | None = None
    audit: dict[str, Any] | None = None


def _etag_for(data: bytes) -> str:
    return f'"{hashlib.sha256(data).hexdigest()}"'


def _is_not_modified(request: Request, etag: str) -> bool:
    inm = request.headers.get("if-none-match")
    if not inm:
        return False
    tags = [t.strip() for t in inm.split(",")]
    return "*" in tags or etag in tags or f"W/{etag}" in tags


def _wants_webp(request: Request, fmt: str | None) -> bool:
    if fmt is not None:
        return fmt.strip().lower() == "webp"
    accept = (request.headers.get("accept") or "").lower()
    if "image/webp" not in accept:
        return False
    if "image/png" not in accept:
        return True
    return accept.index("image/webp") < accept.index("image/png")


def _encode_webp_delivery(png_bytes: bytes) -> bytes | None:
    if "WEBP" not in Image.SAVE:
        return None
    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=85, method=4)
            out = buf.getvalue()
            return out if len(out) < len(png_bytes) else None
    except Exception:
        return None


def _parse_bool(val: str | bool | None, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return val.strip().lower() in ("1", "true", "yes", "on")


def _parse_keep_metadata(val: str | bool | None) -> KeepMetadataMode:
    if val is None:
        return "none"
    if isinstance(val, bool):
        return val
    low = val.strip().lower()
    if low in ("true", "1", "yes", "all"):
        return "all"
    if low in ("false", "0", "no", "none", ""):
        return "none"
    if low == "color":
        return "color"
    raise HTTPException(status_code=422, detail=f"Invalid keep_metadata value: {val!r}")


def _validate_compression_params(
    *,
    mode: str | None,
    preset: str,
    quality_target: float | None,
    max_colors: int,
    dithering: float | None,
) -> None:
    if preset not in PRESETS:
        raise HTTPException(status_code=422, detail=f"Unknown preset: {preset}")
    if mode is not None and mode not in ("lossless", "lossy"):
        raise HTTPException(status_code=422, detail=f"Invalid mode: {mode}")
    if quality_target is not None and not (0.5 <= quality_target <= 1.0):
        raise HTTPException(status_code=422, detail="quality_target must be between 0.5 and 1.0")
    if not (2 <= max_colors <= 256):
        raise HTTPException(status_code=422, detail="max_colors must be between 2 and 256")
    if dithering is not None and not (0.0 <= dithering <= 1.0):
        raise HTTPException(status_code=422, detail="dithering must be between 0.0 and 1.0")


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size ({max_bytes} bytes)",
            )
    return bytes(buf)


@router.post(
    "/compress",
    summary="Compress a single PNG image (multipart file upload or JSON URL)",
    responses={
        200: {
            "description": "Compressed PNG binary or JSON metadata with download URL",
            "content": {"image/png": {}, "application/json": {}},
        }
    },
)
async def compress_single_endpoint(
    request: Request,
    principal: AuthenticatedKey = require_api_key("compress"),
) -> Response:
    container = get_container(request)
    settings = container.settings
    content_type = (request.headers.get("content-type") or "").lower()

    raw_bytes: bytes
    output_mode: str = "binary"

    if content_type.startswith("application/json"):
        try:
            body_raw = await request.json()
            payload = CompressJSONRequest.model_validate(body_raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {exc}") from exc

        target_url = payload.url or payload.image_url
        if not target_url:
            raise HTTPException(status_code=422, detail="JSON body must provide 'url' or 'image_url'")

        try:
            raw_bytes = fetch_url_safely(
                target_url,
                max_bytes=settings.max_file_bytes,
                timeout_seconds=settings.ssrf_timeout_seconds,
                max_redirects=settings.ssrf_max_redirects,
                allow_private=settings.ssrf_allow_private,
            )
        except SSRFBlockedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        mode = payload.mode
        preset = payload.preset
        quality_target = payload.quality_target
        keep_metadata: KeepMetadataMode = payload.keep_metadata
        keep_color_chunks = payload.keep_color_chunks
        max_colors = payload.max_colors
        dithering = payload.dithering
        keep_interlaced = payload.keep_interlaced
        include_audit = payload.audit
        output_mode = payload.output

    elif content_type.startswith("multipart/form-data"):
        form = await request.form()
        file_obj = form.get("file")
        if file_obj is None or not hasattr(file_obj, "read"):
            raise HTTPException(status_code=422, detail="Multipart form must include a 'file' field")

        raw_bytes = await _read_upload_bounded(file_obj, settings.max_file_bytes)  # type: ignore[arg-type]

        def _get_str(name: str, default: str | None = None) -> str | None:
            v = form.get(name)
            return str(v) if v is not None else default

        mode = _get_str("mode")
        preset = _get_str("preset", "balanced") or "balanced"
        qt_str = _get_str("quality_target")
        quality_target = float(qt_str) if qt_str is not None and qt_str != "" else None
        keep_metadata = _parse_keep_metadata(_get_str("keep_metadata"))
        keep_color_chunks = _parse_bool(_get_str("keep_color_chunks"), False)
        mc_str = _get_str("max_colors")
        max_colors = int(mc_str) if mc_str is not None and mc_str != "" else 256
        d_str = _get_str("dithering")
        dithering = float(d_str) if d_str is not None and d_str != "" else None
        keep_interlaced = _parse_bool(_get_str("keep_interlaced"), False)
        include_audit = _parse_bool(_get_str("audit"), False)
        output_mode = (_get_str("output", "binary") or "binary").lower()
    else:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Content-Type must be multipart/form-data or application/json",
        )

    if output_mode not in ("binary", "url"):
        raise HTTPException(status_code=422, detail="output must be 'binary' or 'url'")

    _validate_compression_params(
        mode=mode,
        preset=preset,
        quality_target=quality_target,
        max_colors=max_colors,
        dithering=dithering,
    )

    # Check incoming byte quota prior to CPU work
    with container.db.session() as db:
        ok, reason = check_monthly_quota(
            db,
            key_id=principal.id,
            quota_bytes=principal.monthly_quota_bytes,
            quota_requests=principal.monthly_quota_requests,
            incoming_bytes=len(raw_bytes),
        )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=reason or "Monthly byte quota exceeded",
            headers={"Retry-After": str(seconds_until_next_month())},
        )

    options = CompressionOptions(
        mode=mode,  # type: ignore[arg-type]
        preset=preset,  # type: ignore[arg-type]
        quality_target=quality_target,
        keep_metadata=keep_metadata,
        keep_color_chunks=keep_color_chunks,
        max_colors=max_colors,
        dithering=dithering,
        keep_interlaced=keep_interlaced,
        max_file_bytes=settings.max_file_bytes,
        max_width=settings.max_width,
        max_height=settings.max_height,
        max_pixels=settings.max_pixels,
    )

    try:
        with ThreadPoolExecutor(max_workers=1) as exec_one:
            fut = exec_one.submit(compress_png, raw_bytes, options)
            result = fut.result(timeout=settings.job_timeout_seconds)
    except FutureTimeout as exc:
        COMPRESSION_JOBS_TOTAL.labels(mode=mode or "auto", preset=preset, outcome="timeout").inc()
        raise HTTPException(status_code=504, detail="Compression timed out") from exc
    except PNGValidationError as exc:
        COMPRESSION_JOBS_TOTAL.labels(mode=mode or "auto", preset=preset, outcome="invalid").inc()
        code = status.HTTP_413_CONTENT_TOO_LARGE if exc.code == "file_too_large" else 400
        raise HTTPException(status_code=code, detail={"error": exc.code, "message": exc.message}) from exc

    COMPRESSION_JOBS_TOTAL.labels(mode=result.mode, preset=result.preset, outcome="ok").inc()
    COMPRESSION_BYTES_IN.labels(mode=result.mode).inc(result.original_size)
    COMPRESSION_BYTES_OUT.labels(mode=result.mode).inc(result.compressed_size)
    COMPRESSION_DURATION_SECONDS.labels(mode=result.mode, preset=result.preset).observe(
        result.processing_ms / 1000.0
    )

    with container.db.session() as db:
        db.add(
            UsageRecord(
                key_id=principal.id,
                month_bucket=current_month_bucket(),
                endpoint="/v1/compress",
                mode=result.mode,
                preset=result.preset,
                bytes_in=result.original_size,
                bytes_out=result.compressed_size,
                savings_bytes=max(0, result.original_size - result.compressed_size),
                processing_ms=result.processing_ms,
                created_at=utcnow(),
            )
        )
        db.flush()
        quota_status = get_monthly_quota_status(
            db,
            key_id=principal.id,
            quota_bytes=principal.monthly_quota_bytes,
            quota_requests=principal.monthly_quota_requests,
        )

    receipt_dict = result.audit_receipt.to_dict() if result.audit_receipt is not None else None
    headers = {
        "X-Original-Size": str(result.original_size),
        "X-Compressed-Size": str(result.compressed_size),
        "X-Savings-Percent": str(result.savings_percent),
        "X-Compression-Mode": result.mode,
        "X-Quality-Score": str(result.quality_score),
        "X-Processing-Ms": str(result.processing_ms),
        "X-Bit-Exact": str(result.bit_exact).lower(),
        "X-Returned-Original": str(result.returned_original).lower(),
        "X-Quota-Remaining-Requests": str(quota_status.remaining_requests),
        "X-Quota-Remaining-Bytes": str(quota_status.remaining_bytes),
        "X-Quota-Used-Percent": str(quota_status.used_percent),
        "X-Quota-Warning": quota_status.warning,
    }
    if receipt_dict is not None:
        headers["X-Input-SHA256"] = receipt_dict["input_sha256"]
        headers["X-Output-SHA256"] = receipt_dict["output_sha256"]
        headers["X-Pixel-SHA256"] = receipt_dict["output_pixel_sha256"]

    audit_url: str | None = None
    if include_audit and receipt_dict is not None:
        audit_token = f"aud_{principal.id}_{uuid.uuid4().hex}"
        container.blob_store.put(
            audit_token,
            json.dumps(receipt_dict, indent=2, sort_keys=True).encode("utf-8"),
            ttl_seconds=settings.blob_ttl_seconds,
        )
        audit_url = f"/v1/audits/{audit_token}"
        headers["X-Audit-Receipt-Url"] = audit_url

    if output_mode == "url":
        token = f"art_{principal.id}_{uuid.uuid4().hex}"
        container.blob_store.put(token, result.output_bytes, ttl_seconds=settings.blob_ttl_seconds)
        direct_url = container.blob_store.presigned_get_url(token, expires_in=settings.blob_ttl_seconds)
        payload_out = CompressURLResponse(
            original_size=result.original_size,
            compressed_size=result.compressed_size,
            savings_percent=result.savings_percent,
            mode=result.mode,
            preset=result.preset,
            quality_score=result.quality_score,
            dssim=result.dssim,
            bit_exact=result.bit_exact,
            returned_original=result.returned_original,
            processing_ms=result.processing_ms,
            width=result.width,
            height=result.height,
            download_url=f"/v1/artifacts/{token}",
            direct_download_url=direct_url,
            expires_in_seconds=settings.blob_ttl_seconds,
            audit_url=audit_url,
            audit=receipt_dict if include_audit else None,
        )
        return JSONResponse(content=payload_out.model_dump(exclude_none=True), headers=headers)

    return Response(content=result.output_bytes, media_type="image/png", headers=headers)


@router.get("/artifacts/{token}", summary="Download a compressed PNG artifact (supports WebP negotiation)")
def download_artifact(
    token: str,
    request: Request,
    format: Literal["png", "webp"] | None = Query(default=None),
    principal: AuthenticatedKey = require_api_key("compress"),
) -> Response:
    if not token.startswith(f"art_{principal.id}_"):
        raise HTTPException(status_code=403, detail="Artifact does not belong to this API key")
    container = get_container(request)
    try:
        data = container.blob_store.get(token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid artifact token") from exc
    if data is None:
        raise HTTPException(status_code=404, detail="Artifact not found or expired")

    delivery_bytes = data
    delivery_media = "image/png"
    delivery_fmt = "png"
    if _wants_webp(request, format):
        webp_cand = _encode_webp_delivery(data)
        if webp_cand is not None:
            delivery_bytes = webp_cand
            delivery_media = "image/webp"
            delivery_fmt = "webp"

    etag = _etag_for(delivery_bytes)
    cache_headers = {
        "ETag": etag,
        "Cache-Control": f"private, max-age={container.settings.blob_ttl_seconds}, immutable",
        "Vary": "Accept",
        "X-Master-Format": "png",
        "X-Delivery-Format": delivery_fmt,
    }
    if _is_not_modified(request, etag):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=cache_headers)
    return Response(content=delivery_bytes, media_type=delivery_media, headers=cache_headers)


@router.get("/audits/{token}", summary="Download a temporary deterministic compression audit receipt")
def download_audit_receipt(
    token: str,
    request: Request,
    principal: AuthenticatedKey = require_api_key("compress"),
) -> Response:
    if not token.startswith(f"aud_{principal.id}_"):
        raise HTTPException(status_code=403, detail="Audit receipt does not belong to this API key")
    container = get_container(request)
    try:
        data = container.blob_store.get(token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid audit receipt token") from exc
    if data is None:
        raise HTTPException(status_code=404, detail="Audit receipt not found or expired")
    etag = _etag_for(data)
    cache_headers = {
        "ETag": etag,
        "Cache-Control": f"private, max-age={container.settings.blob_ttl_seconds}, immutable",
    }
    if _is_not_modified(request, etag):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=cache_headers)
    return Response(content=data, media_type="application/json", headers=cache_headers)


@router.post("/compress/batch", status_code=status.HTTP_202_ACCEPTED, summary="Queue batch PNG compression")
async def compress_batch_endpoint(
    request: Request,
    principal: AuthenticatedKey = require_api_key("batch"),
) -> dict[str, Any]:
    container = get_container(request)
    settings = container.settings
    form = await request.form()

    files = [v for k, v in form.multi_items() if k == "files" and hasattr(v, "read")]
    if not files:
        raise HTTPException(status_code=422, detail="Provide one or more PNG files under 'files'")
    if len(files) > settings.max_batch_files:
        raise HTTPException(
            status_code=422,
            detail=f"Batch exceeds max_batch_files={settings.max_batch_files}",
        )

    def _get_str(name: str, default: str | None = None) -> str | None:
        v = form.get(name)
        return str(v) if v is not None else default

    mode = _get_str("mode")
    preset = _get_str("preset", "balanced") or "balanced"
    qt_str = _get_str("quality_target")
    quality_target = float(qt_str) if qt_str is not None and qt_str != "" else None
    keep_metadata = _parse_keep_metadata(_get_str("keep_metadata"))
    keep_color_chunks = _parse_bool(_get_str("keep_color_chunks"), False)
    mc_str = _get_str("max_colors")
    max_colors = int(mc_str) if mc_str is not None and mc_str != "" else 256
    d_str = _get_str("dithering")
    dithering = float(d_str) if d_str is not None and d_str != "" else None

    _validate_compression_params(
        mode=mode,
        preset=preset,
        quality_target=quality_target,
        max_colors=max_colors,
        dithering=dithering,
    )

    job_id = str(uuid.uuid4())
    staged_items: list[BatchItemInput] = []
    total_bytes = 0

    for idx, upload in enumerate(files):
        raw = await _read_upload_bounded(upload, settings.max_file_bytes)  # type: ignore[arg-type]
        total_bytes += len(raw)
        blob_key = f"in_{job_id}_{idx}"
        container.blob_store.put(blob_key, raw, ttl_seconds=settings.blob_ttl_seconds)
        staged_items.append(BatchItemInput(filename=getattr(upload, "filename", None) or f"image_{idx}.png", blob_key=blob_key))

    with container.db.session() as db:
        ok, reason = check_monthly_quota(
            db,
            key_id=principal.id,
            quota_bytes=principal.monthly_quota_bytes,
            quota_requests=principal.monthly_quota_requests,
            incoming_bytes=total_bytes,
        )
        if not ok:
            for item in staged_items:
                container.blob_store.delete(item.blob_key)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=reason or "Monthly quota exceeded",
                headers={"Retry-After": str(seconds_until_next_month())},
            )
        db.add(
            JobRecord(
                id=job_id,
                key_id=principal.id,
                status="queued",
                total_files=len(staged_items),
                completed_files=0,
                created_at=utcnow(),
            )
        )

    options = CompressionOptions(
        mode=mode,  # type: ignore[arg-type]
        preset=preset,  # type: ignore[arg-type]
        quality_target=quality_target,
        keep_metadata=keep_metadata,
        keep_color_chunks=keep_color_chunks,
        max_colors=max_colors,
        dithering=dithering,
        max_file_bytes=settings.max_file_bytes,
        max_width=settings.max_width,
        max_height=settings.max_height,
        max_pixels=settings.max_pixels,
    )
    container.dispatcher.enqueue_batch(
        job_id=job_id,
        key_id=principal.id,
        items=staged_items,
        options=options,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "total_files": len(staged_items),
        "status_url": f"/v1/jobs/{job_id}",
        "result_url": f"/v1/jobs/{job_id}/result",
    }


@router.get("/jobs/{job_id}", summary="Inspect batch compression job status")
def get_job_status(
    job_id: str,
    request: Request,
    principal: AuthenticatedKey = require_api_key("batch"),
) -> dict[str, Any]:
    container = get_container(request)
    with container.db.session() as db:
        job = db.get(JobRecord, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.key_id != principal.id:
            raise HTTPException(status_code=403, detail="Job does not belong to this API key")
        summary = json.loads(job.summary_json) if job.summary_json else None
        return {
            "job_id": job.id,
            "status": job.status,
            "total_files": job.total_files,
            "completed_files": job.completed_files,
            "summary": summary,
            "error_message": job.error_message,
            "created_at": job.created_at.isoformat(),
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "expires_at": job.expires_at.isoformat() if job.expires_at else None,
        }


@router.get("/jobs/{job_id}/result", summary="Download batch job ZIP archive")
def get_job_result(
    job_id: str,
    request: Request,
    principal: AuthenticatedKey = require_api_key("batch"),
) -> Response:
    container = get_container(request)
    with container.db.session() as db:
        job = db.get(JobRecord, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.key_id != principal.id:
            raise HTTPException(status_code=403, detail="Job does not belong to this API key")
        if job.status in ("queued", "processing"):
            raise HTTPException(status_code=409, detail=f"Job is still {job.status}")
        if job.status == "failed" or not job.result_blob_key:
            raise HTTPException(status_code=500, detail=job.error_message or "Job failed")
        blob_key = job.result_blob_key

    zip_bytes = container.blob_store.get(blob_key)
    if zip_bytes is None:
        raise HTTPException(status_code=410, detail="Job result expired and was deleted")

    etag = _etag_for(zip_bytes)
    cache_headers = {
        "Content-Disposition": f'attachment; filename="pngc_batch_{job_id[:8]}.zip"',
        "ETag": etag,
        "Cache-Control": f"private, max-age={container.settings.blob_ttl_seconds}, immutable",
    }
    if _is_not_modified(request, etag):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=cache_headers)

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers=cache_headers,
    )


@router.post("/pipeline", summary="Run a declarative multi-step PNG workflow (validate, compress, assert_quality, emit_variant, audit)")
async def run_pipeline_endpoint(
    request: Request,
    principal: AuthenticatedKey = require_api_key("compress"),
) -> dict[str, Any]:
    container = get_container(request)
    settings = container.settings
    form = await request.form()
    file_obj = form.get("file")
    if file_obj is None or not hasattr(file_obj, "read"):
        raise HTTPException(status_code=422, detail="Multipart form must include a 'file' field")
    steps_raw = form.get("steps")
    if not steps_raw:
        raise HTTPException(status_code=422, detail="Multipart form must include a JSON 'steps' field")
    try:
        steps = json.loads(str(steps_raw))
        if not isinstance(steps, list):
            raise ValueError("'steps' must be a JSON array")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid steps JSON: {exc}") from exc

    raw_bytes = await _read_upload_bounded(file_obj, settings.max_file_bytes)  # type: ignore[arg-type]
    with container.db.session() as db:
        ok, reason = check_monthly_quota(
            db,
            key_id=principal.id,
            quota_bytes=principal.monthly_quota_bytes,
            quota_requests=principal.monthly_quota_requests,
            incoming_bytes=len(raw_bytes),
        )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=reason or "Monthly quota exceeded",
            headers={"Retry-After": str(seconds_until_next_month())},
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as exec_one:
            fut = exec_one.submit(
                run_workflow,
                raw_bytes,
                steps,
                max_file_bytes=settings.max_file_bytes,
                max_width=settings.max_width,
                max_height=settings.max_height,
                max_pixels=settings.max_pixels,
            )
            wf = fut.result(timeout=settings.job_timeout_seconds)
    except FutureTimeout as exc:
        raise HTTPException(status_code=504, detail="Pipeline timed out") from exc
    except WorkflowError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PNGValidationError as exc:
        code = status.HTTP_413_CONTENT_TOO_LARGE if exc.code == "file_too_large" else 400
        raise HTTPException(status_code=code, detail={"error": exc.code, "message": exc.message}) from exc

    master_token = f"art_{principal.id}_{uuid.uuid4().hex}"
    container.blob_store.put(master_token, wf.master_bytes, ttl_seconds=settings.blob_ttl_seconds)
    master_direct_url = container.blob_store.presigned_get_url(master_token, expires_in=settings.blob_ttl_seconds)

    audit_url: str | None = None
    if wf.audit_receipt is not None:
        aud_token = f"aud_{principal.id}_{uuid.uuid4().hex}"
        container.blob_store.put(
            aud_token,
            json.dumps(wf.audit_receipt, indent=2, sort_keys=True).encode("utf-8"),
            ttl_seconds=settings.blob_ttl_seconds,
        )
        audit_url = f"/v1/audits/{aud_token}"

    variant_entries: list[dict[str, Any]] = []
    for var in wf.variants:
        vtok = f"art_{principal.id}_{uuid.uuid4().hex}"
        container.blob_store.put(vtok, var.data, ttl_seconds=settings.blob_ttl_seconds)
        variant_entries.append(
            {
                "format": var.format,
                "mime_type": var.mime_type,
                "size_bytes": var.size_bytes,
                "smaller_than_master": var.smaller_than_master,
                "download_url": f"/v1/artifacts/{vtok}",
                "direct_download_url": container.blob_store.presigned_get_url(
                    vtok, expires_in=settings.blob_ttl_seconds
                ),
            }
        )

    bytes_out = wf.master_result.compressed_size if wf.master_result else len(wf.master_bytes)
    with container.db.session() as db:
        db.add(
            UsageRecord(
                key_id=principal.id,
                month_bucket=current_month_bucket(),
                endpoint="/v1/pipeline",
                mode=wf.master_result.mode if wf.master_result else "lossless",
                preset=wf.master_result.preset if wf.master_result else "validate-only",
                bytes_in=len(raw_bytes),
                bytes_out=bytes_out,
                savings_bytes=max(0, len(raw_bytes) - bytes_out),
                processing_ms=wf.total_ms,
                created_at=utcnow(),
            )
        )
        db.flush()
        quota_status = get_monthly_quota_status(
            db,
            key_id=principal.id,
            quota_bytes=principal.monthly_quota_bytes,
            quota_requests=principal.monthly_quota_requests,
        )

    return {
        "status": "completed",
        "width": wf.width,
        "height": wf.height,
        "total_ms": wf.total_ms,
        "master": {
            "download_url": f"/v1/artifacts/{master_token}",
            "direct_download_url": master_direct_url,
            "size_bytes": len(wf.master_bytes),
        },
        "audit_url": audit_url,
        "audit": wf.audit_receipt,
        "variants": variant_entries,
        "steps": wf.step_reports,
        "quota": {
            "remaining_requests": quota_status.remaining_requests,
            "remaining_bytes": quota_status.remaining_bytes,
            "used_percent": quota_status.used_percent,
            "warning": quota_status.warning,
        },
    }
