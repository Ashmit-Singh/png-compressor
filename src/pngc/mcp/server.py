"""Zero-dependency JSON-RPC 2.0 stdio MCP server for PNGC.

Exposes deterministic PNG compression, preset comparison, quality auditing, and
capability discovery so AI agents can optimize and verify assets without
relying on external services or generative models.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from PIL import Image

from pngc import __version__
from pngc.engine.entropy import has_native_zopfli
from pngc.engine.interlacing import decode_png_to_rgba_array
from pngc.engine.metrics import evaluate_quality
from pngc.engine.pipeline import PRESETS, CompressionOptions, compress_png
from pngc.engine.png_chunks import CRITICAL_CHUNKS, TRANSPARENCY_CHUNKS
from pngc.engine.validator import PNGValidationError, validate_and_decode_png
from pngc.engine.workflow import WorkflowError, run_workflow

try:
    import oxipng as _pyoxipng  # type: ignore[import-not-found]
except ImportError:
    _pyoxipng = None

try:
    import imagequant as _imagequant  # type: ignore[import-not-found]
except ImportError:
    _imagequant = None

MCP_PROTOCOL_VERSION = "2024-11-05"


def detect_delivery_codecs() -> dict[str, bool]:
    """Detect which delivery formats the runtime Pillow build can actually encode."""
    saved = Image.SAVE
    return {
        "png": True,
        "webp": "WEBP" in saved,
        "avif": "AVIF" in saved,
        "jxl": "JXL" in saved,
    }


def _ancillary_names(chunks) -> list[str]:
    return [
        c.chunk_type.decode("ascii", "replace")
        for c in chunks
        if c.chunk_type not in CRITICAL_CHUNKS and c.chunk_type not in TRANSPARENCY_CHUNKS
    ]


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "compress_png",
        "description": (
            "Compress a local PNG file using PNGC's deterministic 9-stage pipeline. "
            "Returns size savings, perceptual quality metrics (SSIM, MS-SSIM, CIEDE2000), "
            "and a verifiable AuditReceipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to source PNG file"},
                "output_path": {
                    "type": "string",
                    "description": "Optional output PNG path (defaults to <stem>.min.png)",
                },
                "preset": {
                    "type": "string",
                    "enum": list(PRESETS.keys()),
                    "default": "balanced",
                },
                "keep_metadata": {
                    "type": "string",
                    "enum": ["none", "color", "all"],
                    "default": "none",
                },
                "quality_target": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 1.0,
                    "description": "Optional SSIM floor (implies lossy mode except under forensic)",
                },
                "max_colors": {"type": "integer", "minimum": 2, "maximum": 256, "default": 256},
                "audit_path": {
                    "type": "string",
                    "description": "Optional path to write the JSON AuditReceipt sidecar",
                },
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "compare_presets",
        "description": (
            "Benchmark multiple PNGC presets against a single PNG file and recommend the best "
            "preset for a target goal without overwriting the source file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to source PNG file"},
                "presets": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(PRESETS.keys())},
                    "description": "Presets to evaluate (defaults to fast, balanced, forensic, lossy-high, lossy-balanced)",
                },
                "goal": {
                    "type": "string",
                    "enum": ["lossless", "archival", "smallest_above_ssim"],
                    "default": "lossless",
                },
                "min_ssim": {"type": "number", "minimum": 0.5, "maximum": 1.0, "default": 0.95},
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "audit_png_quality",
        "description": (
            "Compare a reference PNG and a candidate PNG deterministically, reporting file/pixel "
            "SHA-256 hashes, bit-exactness, SSIM, MS-SSIM, DSSIM, PSNR, CIEDE2000 delta-E, and chunk diff."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "reference_path": {"type": "string", "description": "Path to original/reference PNG"},
                "candidate_path": {"type": "string", "description": "Path to compressed/candidate PNG"},
                "ignore_transparent_rgb": {"type": "boolean", "default": False},
            },
            "required": ["reference_path", "candidate_path"],
        },
    },
    {
        "name": "list_presets_and_capabilities",
        "description": (
            "List PNGC version, presets, native accelerators, runtime delivery codecs, and license policy."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_pipeline",
        "description": (
            "Execute a declarative multi-step workflow (validate, compress, assert_quality, "
            "emit_variant, audit) on a local PNG file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to source PNG file"},
                "output_path": {"type": "string", "description": "Optional output path for compressed master PNG"},
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Ordered step objects with a 'type' field",
                },
            },
            "required": ["input_path", "steps"],
        },
    },
]


def _tool_compress_png(args: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(str(args["input_path"]))
    if not input_path.is_file():
        raise ValueError(f"Input file not found: {input_path}")
    preset = str(args.get("preset", "balanced"))
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}")
    keep_metadata = str(args.get("keep_metadata", "none"))
    quality_target = args.get("quality_target")
    mode = "lossy" if (quality_target is not None and preset != "forensic") else None
    max_colors = int(args.get("max_colors", 256))

    raw = input_path.read_bytes()
    opts = CompressionOptions(
        mode=mode,  # type: ignore[arg-type]
        preset=preset,  # type: ignore[arg-type]
        quality_target=float(quality_target) if quality_target is not None else None,
        keep_metadata=keep_metadata,  # type: ignore[arg-type]
        max_colors=max_colors,
    )
    res = compress_png(raw, opts)
    output_path = Path(str(args["output_path"])) if args.get("output_path") else input_path.with_name(
        f"{input_path.stem}.min.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(res.output_bytes)

    receipt = res.audit_receipt.to_dict() if res.audit_receipt is not None else None
    audit_path_str: str | None = None
    if args.get("audit_path") and receipt is not None:
        audit_path = Path(str(args["audit_path"]))
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        audit_path_str = str(audit_path)

    return {
        "output_path": str(output_path),
        "audit_path": audit_path_str,
        "mode": res.mode,
        "preset": res.preset,
        "original_size": res.original_size,
        "compressed_size": res.compressed_size,
        "savings_percent": res.savings_percent,
        "ssim": res.quality_score,
        "dssim": res.dssim,
        "bit_exact": res.bit_exact,
        "processing_ms": res.processing_ms,
        "audit": receipt,
    }


def _tool_compare_presets(args: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(str(args["input_path"]))
    if not input_path.is_file():
        raise ValueError(f"Input file not found: {input_path}")
    raw = input_path.read_bytes()
    presets = args.get("presets") or ["fast", "balanced", "forensic", "lossy-high", "lossy-balanced"]
    goal = str(args.get("goal", "lossless"))
    min_ssim = float(args.get("min_ssim", 0.95))

    rows: list[dict[str, Any]] = []
    for p in presets:
        if p not in PRESETS:
            raise ValueError(f"Unknown preset: {p}")
        res = compress_png(raw, CompressionOptions(preset=p))  # type: ignore[arg-type]
        receipt = res.audit_receipt.to_dict() if res.audit_receipt is not None else {}
        rows.append(
            {
                "preset": p,
                "mode": res.mode,
                "compressed_size": res.compressed_size,
                "savings_percent": res.savings_percent,
                "processing_ms": res.processing_ms,
                "bit_exact": res.bit_exact,
                "ssim": res.quality_score,
                "ms_ssim": receipt.get("ms_ssim", 1.0),
                "delta_e_mean": receipt.get("delta_e_mean", 0.0),
                "delta_e_p95": receipt.get("delta_e_p95", 0.0),
                "chunks_preserved": receipt.get("chunks_preserved", []),
            }
        )

    if goal == "archival":
        eligible = [r for r in rows if r["preset"] == "forensic"] or [r for r in rows if r["bit_exact"]]
    elif goal == "smallest_above_ssim":
        eligible = [r for r in rows if r["ssim"] >= min_ssim]
    else:
        eligible = [r for r in rows if r["bit_exact"]]

    recommended = min(eligible, key=lambda r: (r["compressed_size"], r["processing_ms"])) if eligible else None
    return {
        "input_path": str(input_path),
        "original_size": len(raw),
        "goal": goal,
        "recommended": recommended["preset"] if recommended else None,
        "results": rows,
    }


def _tool_audit_png_quality(args: dict[str, Any]) -> dict[str, Any]:
    ref_path = Path(str(args["reference_path"]))
    cand_path = Path(str(args["candidate_path"]))
    if not ref_path.is_file():
        raise ValueError(f"Reference file not found: {ref_path}")
    if not cand_path.is_file():
        raise ValueError(f"Candidate file not found: {cand_path}")
    ignore_transparent_rgb = bool(args.get("ignore_transparent_rgb", False))

    ref_bytes = ref_path.read_bytes()
    cand_bytes = cand_path.read_bytes()
    v_ref = validate_and_decode_png(ref_bytes)
    v_cand = validate_and_decode_png(cand_bytes)
    arr_ref, _ = decode_png_to_rgba_array(ref_bytes, v_ref.chunks, v_ref.ihdr, v_ref.image)
    arr_cand, _ = decode_png_to_rgba_array(cand_bytes, v_cand.chunks, v_cand.ihdr, v_cand.image)
    if arr_ref.shape != arr_cand.shape:
        raise ValueError(f"Image dimensions differ: {arr_ref.shape[:2]} vs {arr_cand.shape[:2]}")

    q = evaluate_quality(arr_ref, arr_cand, ignore_transparent_rgb=ignore_transparent_rgb)
    in_names = _ancillary_names(v_ref.chunks)
    out_names = _ancillary_names(v_cand.chunks)
    remaining = list(out_names)
    stripped: list[str] = []
    for name in in_names:
        if name in remaining:
            remaining.remove(name)
        else:
            stripped.append(name)

    return {
        "reference_sha256": hashlib.sha256(ref_bytes).hexdigest(),
        "candidate_sha256": hashlib.sha256(cand_bytes).hexdigest(),
        "reference_pixel_sha256": hashlib.sha256(arr_ref.tobytes()).hexdigest(),
        "candidate_pixel_sha256": hashlib.sha256(arr_cand.tobytes()).hexdigest(),
        "reference_size": len(ref_bytes),
        "candidate_size": len(cand_bytes),
        "size_delta_bytes": len(cand_bytes) - len(ref_bytes),
        "pixels_bit_exact": q.bit_exact,
        "ssim": round(q.ssim, 6),
        "ms_ssim": round(q.ms_ssim, 6),
        "dssim": round(q.dssim, 6),
        "psnr": 999.0 if q.psnr == float("inf") else round(q.psnr, 4),
        "delta_e_mean": round(q.delta_e_mean, 4),
        "delta_e_p95": round(q.delta_e_p95, 4),
        "chunks_preserved": out_names,
        "chunks_stripped": stripped,
    }


def _tool_list_capabilities(_args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "pngc",
        "version": __version__,
        "license_policy": {
            "core_engine": "deterministic-no-generative-ai",
            "bundled_ai_weights": False,
        },
        "native_accelerators": {
            "oxipng": _pyoxipng is not None,
            "zopfli": has_native_zopfli(),
            "imagequant": _imagequant is not None,
        },
        "delivery_codecs": detect_delivery_codecs(),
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


def _tool_run_pipeline(args: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(str(args["input_path"]))
    if not input_path.is_file():
        raise ValueError(f"Input file not found: {input_path}")
    steps = args["steps"]
    if not isinstance(steps, list):
        raise ValueError("'steps' must be a list of step objects")
    raw = input_path.read_bytes()
    wf = run_workflow(raw, steps)

    output_path_str: str | None = None
    if args.get("output_path"):
        out_path = Path(str(args["output_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(wf.master_bytes)
        output_path_str = str(out_path)

    return {
        "input_path": str(input_path),
        "output_path": output_path_str,
        "width": wf.width,
        "height": wf.height,
        "master_size_bytes": len(wf.master_bytes),
        "total_ms": wf.total_ms,
        "steps": wf.step_reports,
        "variants": [
            {
                "format": v.format,
                "mime_type": v.mime_type,
                "size_bytes": v.size_bytes,
                "smaller_than_master": v.smaller_than_master,
            }
            for v in wf.variants
        ],
        "audit": wf.audit_receipt,
    }


_TOOL_HANDLERS = {
    "compress_png": _tool_compress_png,
    "compare_presets": _tool_compare_presets,
    "audit_png_quality": _tool_audit_png_quality,
    "list_presets_and_capabilities": _tool_list_capabilities,
    "run_pipeline": _tool_run_pipeline,
}


def handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no id and expect no response
    if msg_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "pngc-mcp", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_DEFINITIONS}}
    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = _TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
            }
        try:
            data = handler(arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2, sort_keys=True)}],
                    "isError": False,
                },
            }
        except (ValueError, WorkflowError, PNGValidationError, KeyError, OSError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio_server(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    """Run the MCP JSON-RPC 2.0 server loop over stdio."""
    for line in stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            stdout.write(json.dumps(err) + "\n")
            stdout.flush()
            continue
        resp = handle_rpc_request(msg)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
