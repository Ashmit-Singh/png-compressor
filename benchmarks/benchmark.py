"""Benchmark pngc presets against original, Pillow optimize=True, and optional external tools."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from rich.console import Console
from rich.table import Table

from pngc import __version__
from pngc.engine.entropy import has_native_zopfli
from pngc.engine.interlacing import decode_png_to_rgba_array
from pngc.engine.metrics import compute_ssim
from pngc.engine.pipeline import PRESETS, CompressionOptions, compress_png
from pngc.engine.validator import validate_and_decode_png
from pngc.mcp.server import detect_delivery_codecs
from tests.corpus_gen import gen_corpus


def _pillow_optimize(raw: bytes) -> tuple[bytes, float]:
    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(raw))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), (time.perf_counter() - t0) * 1000.0


def _run_external_tool(tool: str, args: list[str], raw: bytes) -> tuple[bytes, float] | None:
    exe = shutil.which(tool)
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.png"
        out = Path(td) / "out.png"
        inp.write_bytes(raw)
        cmd = [exe] + [a.replace("{IN}", str(inp)).replace("{OUT}", str(out)) for a in args]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out.exists():
            return None
        return out.read_bytes(), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pngc presets on the synthetic corpus.")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON report to path")
    args = parser.parse_args()

    console = Console()
    corpus = gen_corpus()

    ext_tools = {
        "oxipng -o4": ("oxipng", ["-o", "4", "--strip", "safe", "{IN}", "--out", "{OUT}"]),
        "pngquant": ("pngquant", ["--force", "--output", "{OUT}", "{IN}"]),
        "zopflipng": ("zopflipng", ["-y", "{IN}", "{OUT}"]),
    }
    available_ext = {k: v for k, v in ext_tools.items() if shutil.which(v[0]) is not None}

    table = Table(title="PNGC Benchmark Summary (vs Original & Pillow optimize=True)")
    table.add_column("Corpus Image", style="cyan")
    table.add_column("Target / Preset", style="magenta")
    table.add_column("Orig (B)", justify="right")
    table.add_column("Out (B)", justify="right")
    table.add_column("Savings %", justify="right", style="green")
    table.add_column("Time (ms)", justify="right")
    table.add_column("SSIM", justify="right")
    table.add_column("MS-SSIM", justify="right")
    table.add_column("dE00 mean", justify="right")

    records: list[dict[str, object]] = []

    for name, raw in corpus.items():
        v_in = validate_and_decode_png(raw)
        ref_arr, _ = decode_png_to_rgba_array(raw, v_in.chunks, v_in.ihdr, v_in.image)
        orig_sz = len(raw)

        # Pillow baseline
        pil_bytes, pil_ms = _pillow_optimize(raw)
        pil_sav = ((orig_sz - len(pil_bytes)) / orig_sz) * 100.0
        table.add_row(name, "pillow-opt", str(orig_sz), str(len(pil_bytes)), f"{pil_sav:.2f}%", f"{pil_ms:.1f}", "1.0000", "1.0000", "0.00")
        records.append(
            {
                "image": name,
                "target": "pillow-opt",
                "original_size": orig_sz,
                "compressed_size": len(pil_bytes),
                "savings_percent": round(pil_sav, 2),
                "processing_ms": round(pil_ms, 2),
                "ssim": 1.0,
                "ms_ssim": 1.0,
                "delta_e_mean": 0.0,
                "delta_e_p95": 0.0,
                "bit_exact": True,
            }
        )

        # All pngc presets
        for preset in PRESETS:
            res = compress_png(raw, CompressionOptions(preset=preset))  # type: ignore[arg-type]
            rec = res.audit_receipt.to_dict() if res.audit_receipt is not None else {}
            ms_ssim = float(rec.get("ms_ssim", 1.0))
            de_mean = float(rec.get("delta_e_mean", 0.0))
            de_p95 = float(rec.get("delta_e_p95", 0.0))
            table.add_row(
                name,
                preset,
                str(orig_sz),
                str(res.compressed_size),
                f"{res.savings_percent:.2f}%",
                f"{res.processing_ms:.1f}",
                f"{res.quality_score:.4f}",
                f"{ms_ssim:.4f}",
                f"{de_mean:.2f}",
            )
            records.append(
                {
                    "image": name,
                    "target": preset,
                    "original_size": orig_sz,
                    "compressed_size": res.compressed_size,
                    "savings_percent": res.savings_percent,
                    "processing_ms": res.processing_ms,
                    "ssim": res.quality_score,
                    "ms_ssim": ms_ssim,
                    "delta_e_mean": de_mean,
                    "delta_e_p95": de_p95,
                    "bit_exact": res.bit_exact,
                }
            )

        # Optional external binaries if installed
        for label, (bin_name, args_ext) in available_ext.items():
            ext_res = _run_external_tool(bin_name, args_ext, raw)
            if ext_res is not None:
                eb, ems = ext_res
                v_out = validate_and_decode_png(eb)
                out_arr, _ = decode_png_to_rgba_array(eb, v_out.chunks, v_out.ihdr, v_out.image)
                ssim = compute_ssim(ref_arr, out_arr)
                esav = ((orig_sz - len(eb)) / orig_sz) * 100.0
                table.add_row(name, label, str(orig_sz), str(len(eb)), f"{esav:.2f}%", f"{ems:.1f}", f"{ssim:.4f}", "-", "-")

    console.print(table)
    if args.json_out is not None:
        report = {
            "schema_version": "1.0",
            "encoder_version": __version__,
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "native_accelerators": {"zopfli": has_native_zopfli()},
            "delivery_codecs": detect_delivery_codecs(),
            "results": records,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]Wrote JSON benchmark report to {args.json_out}[/green]")
    if not available_ext:
        console.print(
            "[yellow]Note: External binaries (oxipng, pngquant, zopflipng) not found on PATH; "
            "showing pngc presets + Pillow baseline.[/yellow]"
        )


if __name__ == "__main__":
    main()
