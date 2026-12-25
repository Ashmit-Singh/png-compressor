"""Batch compression job worker supporting Redis queue or local thread pool."""

from __future__ import annotations

import io
import json
import logging
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from pngc.config import Settings
from pngc.engine.pipeline import CompressionOptions, compress_png
from pngc.logging_metrics import COMPRESSION_BYTES_IN, COMPRESSION_BYTES_OUT, COMPRESSION_DURATION_SECONDS, COMPRESSION_JOBS_TOTAL, log_event
from pngc.security.rate_limit import current_month_bucket
from pngc.storage.blob_store import BlobStore
from pngc.storage.db import Database
from pngc.storage.models import JobRecord, UsageRecord, utcnow

logger = logging.getLogger("pngc.worker")

REDIS_JOB_QUEUE_KEY = "pngc:jobs:queue"


@dataclass(slots=True)
class BatchItemInput:
    """Single input item in a batch compression job."""

    filename: str
    blob_key: str


def _safe_arcname(filename: str, index: int) -> str:
    """Sanitize zip archive entry filename to prevent zip-slip."""
    base = Path(filename).name.strip() or f"image_{index}.png"
    base = base.replace("..", "_")
    if not base.lower().endswith(".png"):
        base += ".png"
    return f"{index:03d}_{base}"


def process_batch_job(
    *,
    job_id: str,
    key_id: str,
    items: list[BatchItemInput],
    options: CompressionOptions,
    db: Database,
    blob_store: BlobStore,
    settings: Settings,
) -> None:
    """Execute a batch compression job, store output ZIP in BlobStore, and record telemetry."""
    with db.session() as session:
        job = session.get(JobRecord, job_id)
        if job is None:
            return
        job.status = "processing"

    results_summary: list[dict] = []
    zip_buf = io.BytesIO()
    completed = 0

    try:
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
            for idx, item in enumerate(items):
                raw_bytes = blob_store.get(item.blob_key)
                if raw_bytes is None:
                    results_summary.append(
                        {"filename": item.filename, "status": "error", "error": "Input blob expired"}
                    )
                    continue

                try:
                    with ThreadPoolExecutor(max_workers=1) as exec_one:
                        fut = exec_one.submit(compress_png, raw_bytes, options)
                        res = fut.result(timeout=settings.job_timeout_seconds)

                    arcname = _safe_arcname(item.filename, idx)
                    zf.writestr(arcname, res.output_bytes)
                    completed += 1

                    # Record telemetry without logging image contents
                    COMPRESSION_JOBS_TOTAL.labels(mode=res.mode, preset=res.preset, outcome="ok").inc()
                    COMPRESSION_BYTES_IN.labels(mode=res.mode).inc(res.original_size)
                    COMPRESSION_BYTES_OUT.labels(mode=res.mode).inc(res.compressed_size)
                    COMPRESSION_DURATION_SECONDS.labels(mode=res.mode, preset=res.preset).observe(
                        res.processing_ms / 1000.0
                    )

                    with db.session() as session:
                        session.add(
                            UsageRecord(
                                key_id=key_id,
                                month_bucket=current_month_bucket(),
                                endpoint="/v1/compress/batch",
                                mode=res.mode,
                                preset=res.preset,
                                bytes_in=res.original_size,
                                bytes_out=res.compressed_size,
                                savings_bytes=max(0, res.original_size - res.compressed_size),
                                processing_ms=res.processing_ms,
                                created_at=utcnow(),
                            )
                        )

                    results_summary.append(
                        {
                            "filename": item.filename,
                            "archive_entry": arcname,
                            "status": "ok",
                            "original_size": res.original_size,
                            "compressed_size": res.compressed_size,
                            "savings_percent": res.savings_percent,
                            "mode": res.mode,
                            "quality_score": res.quality_score,
                            "processing_ms": res.processing_ms,
                        }
                    )
                except FutureTimeout:
                    results_summary.append(
                        {"filename": item.filename, "status": "error", "error": "Compression timed out"}
                    )
                except Exception as exc:
                    results_summary.append(
                        {"filename": item.filename, "status": "error", "error": str(exc)}
                    )
                finally:
                    blob_store.delete(item.blob_key)

                with db.session() as session:
                    job = session.get(JobRecord, job_id)
                    if job is not None:
                        job.completed_files = idx + 1

        result_key = f"job_result_{job_id}_{uuid.uuid4().hex[:8]}"
        blob_store.put(result_key, zip_buf.getvalue(), ttl_seconds=settings.blob_ttl_seconds)

        with db.session() as session:
            job = session.get(JobRecord, job_id)
            if job is not None:
                job.status = "completed"
                job.completed_files = len(items)
                job.result_blob_key = result_key
                job.summary_json = json.dumps({"files": results_summary, "succeeded": completed})
                job.completed_at = utcnow()
                job.expires_at = utcnow() + timedelta(seconds=settings.blob_ttl_seconds)
    except Exception as exc:
        log_event(logger, logging.ERROR, "batch_job_failed", job_id=job_id, error=str(exc))
        with db.session() as session:
            job = session.get(JobRecord, job_id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)
                job.completed_at = utcnow()


class JobDispatcher:
    """Dispatches batch jobs to Redis (when configured) or local ThreadPoolExecutor."""

    def __init__(
        self,
        *,
        db: Database,
        blob_store: BlobStore,
        settings: Settings,
        redis_client=None,
    ) -> None:
        self.db = db
        self.blob_store = blob_store
        self.settings = settings
        self.redis_client = redis_client
        self.executor = ThreadPoolExecutor(max_workers=max(1, settings.worker_concurrency))

    def enqueue_batch(
        self,
        *,
        job_id: str,
        key_id: str,
        items: list[BatchItemInput],
        options: CompressionOptions,
    ) -> None:
        if self.redis_client is not None:
            payload = json.dumps(
                {
                    "job_id": job_id,
                    "key_id": key_id,
                    "items": [{"filename": it.filename, "blob_key": it.blob_key} for it in items],
                    "options": {
                        "mode": options.mode,
                        "preset": options.preset,
                        "quality_target": options.quality_target,
                        "keep_metadata": options.keep_metadata,
                        "keep_color_chunks": options.keep_color_chunks,
                        "max_colors": options.max_colors,
                        "dithering": options.dithering,
                        "keep_interlaced": options.keep_interlaced,
                    },
                }
            )
            self.redis_client.rpush(REDIS_JOB_QUEUE_KEY, payload)
            return

        self.executor.submit(
            process_batch_job,
            job_id=job_id,
            key_id=key_id,
            items=items,
            options=options,
            db=self.db,
            blob_store=self.blob_store,
            settings=self.settings,
        )

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False)


def run_redis_worker_loop(db: Database, blob_store: BlobStore, settings: Settings, redis_client) -> None:
    """Blocking worker loop for dedicated Redis worker containers."""
    log_event(logger, logging.INFO, "redis_worker_started", queue=REDIS_JOB_QUEUE_KEY)
    while True:
        item = redis_client.blpop(REDIS_JOB_QUEUE_KEY, timeout=5)
        if item is None:
            blob_store.cleanup_expired()
            continue
        _, raw_payload = item
        data = json.loads(raw_payload)
        opts_d = data["options"]
        opts = CompressionOptions(
            mode=opts_d.get("mode"),
            preset=opts_d.get("preset", "balanced"),
            quality_target=opts_d.get("quality_target"),
            keep_metadata=opts_d.get("keep_metadata", "none"),
            keep_color_chunks=opts_d.get("keep_color_chunks", False),
            max_colors=opts_d.get("max_colors", 256),
            dithering=opts_d.get("dithering"),
            keep_interlaced=opts_d.get("keep_interlaced", False),
            max_file_bytes=settings.max_file_bytes,
            max_width=settings.max_width,
            max_height=settings.max_height,
            max_pixels=settings.max_pixels,
        )
        items = [BatchItemInput(filename=i["filename"], blob_key=i["blob_key"]) for i in data["items"]]
        process_batch_job(
            job_id=data["job_id"],
            key_id=data["key_id"],
            items=items,
            options=opts,
            db=db,
            blob_store=blob_store,
            settings=settings,
        )
