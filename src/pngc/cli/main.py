"""CLI entrypoint (`pngc`) sharing the core compression engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from pngc.config import get_settings
from pngc.engine.pipeline import PRESETS, CompressionOptions, compress_png
from pngc.engine.validator import PNGValidationError
from pngc.queue.worker import run_redis_worker_loop
from pngc.storage.blob_store import LocalDiskBlobStore, S3BlobStore
from pngc.storage.db import Database

app = typer.Typer(
    name="pngc",
    help="Production-grade lossless and SSIM-bounded perceptual lossy PNG compressor.",
    add_completion=False,
)
console = Console()


@app.command("compress")
def compress_cmd(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Input PNG file path"),
    output: Optional[Path] = typer.Option(None, "-o", "--output", help="Output PNG path"),
    in_place: bool = typer.Option(False, "--in-place", help="Overwrite input file in place"),
    preset: str = typer.Option("balanced", "--preset", help=f"Preset: {', '.join(PRESETS)}"),
    lossy: Optional[int] = typer.Option(
        None,
        "--lossy",
        min=50,
        max=100,
        help="Enable lossy mode with SSIM target percentage (e.g. 90 -> 0.90)",
    ),
    quality: Optional[float] = typer.Option(
        None,
        "--quality",
        min=0.5,
        max=1.0,
        help="Explicit SSIM target in [0.5, 1.0] (implies lossy mode)",
    ),
    keep_metadata: str = typer.Option("none", "--keep-metadata", help="none | color | all"),
    max_colors: int = typer.Option(256, "--max-colors", min=2, max=256),
    dithering: Optional[float] = typer.Option(None, "--dithering", min=0.0, max=1.0),
    keep_interlaced: bool = typer.Option(False, "--keep-interlaced"),
    audit_out: Optional[Path] = typer.Option(
        None,
        "--audit",
        help="Write a deterministic JSON audit receipt to this path",
    ),
    print_audit: bool = typer.Option(
        False,
        "--print-audit",
        help="Print the JSON audit receipt to stdout",
    ),
) -> None:
    """Compress a PNG file using the core 9-stage engine."""
    if preset not in PRESETS:
        console.print(f"[red]Unknown preset: {preset}[/red]")
        raise typer.Exit(code=2)

    q_target = quality
    mode = None
    if lossy is not None:
        mode = "lossy"
        q_target = lossy / 100.0
    elif quality is not None:
        mode = "lossy"

    raw = file.read_bytes()
    opts = CompressionOptions(
        mode=mode,  # type: ignore[arg-type]
        preset=preset,  # type: ignore[arg-type]
        quality_target=q_target,
        keep_metadata=keep_metadata,  # type: ignore[arg-type]
        max_colors=max_colors,
        dithering=dithering,
        keep_interlaced=keep_interlaced,
    )
    try:
        res = compress_png(raw, opts)
    except PNGValidationError as exc:
        console.print(f"[red]Validation failed ({exc.code}): {exc.message}[/red]")
        raise typer.Exit(code=1) from exc

    dest = file if in_place else (output or file.with_name(f"{file.stem}.min.png"))
    dest.write_bytes(res.output_bytes)

    receipt_dict = res.audit_receipt.to_dict() if res.audit_receipt is not None else None
    if audit_out is not None and receipt_dict is not None:
        audit_out.write_text(json.dumps(receipt_dict, indent=2, sort_keys=True), encoding="utf-8")

    if print_audit and receipt_dict is not None:
        typer.echo(json.dumps(receipt_dict, indent=2, sort_keys=True))
        return

    table = Table(title="pngc Compression Result")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Output", str(dest))
    table.add_row("Mode / Preset", f"{res.mode} / {res.preset}")
    table.add_row("Original Size", f"{res.original_size:,} B")
    table.add_row("Compressed Size", f"{res.compressed_size:,} B")
    table.add_row("Savings", f"{res.savings_percent:.2f}%")
    table.add_row("SSIM / Bit-exact", f"{res.quality_score:.6f} / {res.bit_exact}")
    if receipt_dict is not None:
        table.add_row("Output SHA-256", receipt_dict["output_sha256"][:16] + "...")
        table.add_row("Chunks Preserved", ", ".join(receipt_dict["chunks_preserved"]) or "none")
        table.add_row("Chunks Stripped", ", ".join(receipt_dict["chunks_stripped"]) or "none")
    if audit_out is not None:
        table.add_row("Audit Receipt", str(audit_out))
    table.add_row("Time", f"{res.processing_ms:.2f} ms")
    console.print(table)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    workers: int = typer.Option(1, "--workers"),
) -> None:
    """Run the FastAPI server via Uvicorn."""
    import uvicorn

    uvicorn.run("pngc.api.app:app", host=host, port=port, workers=workers)


@app.command("worker")
def worker_cmd() -> None:
    """Run the Redis background batch compression worker."""
    import redis  # type: ignore[import-not-found]

    cfg = get_settings()
    if not cfg.redis_url:
        console.print("[red]PNGC_REDIS_URL must be set to run the Redis worker.[/red]")
        raise typer.Exit(code=2)

    db = Database(cfg.database_url)
    db.init_schema()
    blob_store = (
        S3BlobStore(
            bucket=cfg.s3_bucket,
            endpoint_url=cfg.s3_endpoint_url,
            access_key=cfg.s3_access_key,
            secret_key=cfg.s3_secret_key,
            region=cfg.s3_region,
        )
        if cfg.storage_backend == "s3"
        else LocalDiskBlobStore(cfg.local_storage_dir)
    )
    client = redis.Redis.from_url(cfg.redis_url, decode_responses=False)
    run_redis_worker_loop(db, blob_store, cfg, client)


@app.command("mcp")
def mcp_cmd() -> None:
    """Run the first-party stdio MCP server for AI agent workflows."""
    from pngc.mcp.server import run_stdio_server

    run_stdio_server()


if __name__ == "__main__":
    app()
