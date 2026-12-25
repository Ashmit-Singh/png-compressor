"""Declarative multi-step image workflow runner (validate -> compress -> assert -> variants -> audit)."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from pngc.engine.pipeline import PRESETS, CompressionOptions, CompressionResult, compress_png
from pngc.engine.validator import PNGValidationError, validate_and_decode_png

ALLOWED_STEPS = frozenset({"validate", "compress", "assert_quality", "emit_variant", "audit"})


class WorkflowError(ValueError):
    """Raised when a declarative pipeline specification is invalid or fails a quality gate."""


@dataclass(slots=True)
class WorkflowVariant:
    """Encoded delivery variant generated during a workflow."""

    format: str
    mime_type: str
    data: bytes
    size_bytes: int
    smaller_than_master: bool


@dataclass(slots=True)
class WorkflowResult:
    """Outcome of running a declarative multi-step image workflow."""

    master_bytes: bytes
    master_result: CompressionResult | None
    audit_receipt: dict[str, Any] | None
    variants: list[WorkflowVariant] = field(default_factory=list)
    step_reports: list[dict[str, Any]] = field(default_factory=list)
    total_ms: float = 0.0
    width: int = 0
    height: int = 0


def _encode_variant(png_bytes: bytes, fmt: str, quality: int) -> tuple[bytes, str] | None:
    fmt_low = fmt.lower()
    if fmt_low == "png":
        return png_bytes, "image/png"
    fmt_upper = fmt_low.upper()
    if fmt_upper not in Image.SAVE:
        return None
    mime_map = {
        "webp": "image/webp",
        "avif": "image/avif",
        "jxl": "image/jxl",
    }
    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            buf = io.BytesIO()
            save_kwargs: dict[str, Any] = {"quality": max(1, min(100, quality))}
            if fmt_low == "webp":
                save_kwargs["method"] = 4
            img.save(buf, format=fmt_upper, **save_kwargs)
            return buf.getvalue(), mime_map.get(fmt_low, f"image/{fmt_low}")
    except Exception:
        return None


def validate_workflow_steps(steps: list[dict[str, Any]]) -> None:
    """Validate step names and basic parameter ranges before execution."""
    if not steps:
        raise WorkflowError("Pipeline must contain at least one step")
    if len(steps) > 12:
        raise WorkflowError("Pipeline cannot exceed 12 steps")
    for idx, step in enumerate(steps):
        if not isinstance(step, dict) or "type" not in step:
            raise WorkflowError(f"Step {idx} must be an object with a 'type' field")
        stype = step["type"]
        if stype not in ALLOWED_STEPS:
            raise WorkflowError(f"Step {idx} has unknown type {stype!r}; allowed: {sorted(ALLOWED_STEPS)}")
        if stype == "compress":
            preset = step.get("preset", "balanced")
            if preset not in PRESETS:
                raise WorkflowError(f"Step {idx}: unknown preset {preset!r}")
        if stype == "emit_variant":
            fmt = str(step.get("format", "webp")).lower()
            if fmt not in ("png", "webp", "avif", "jxl"):
                raise WorkflowError(f"Step {idx}: unsupported variant format {fmt!r}")


def run_workflow(
    raw_bytes: bytes,
    steps: list[dict[str, Any]],
    *,
    max_file_bytes: int = 20 * 1024 * 1024,
    max_width: int = 16384,
    max_height: int = 16384,
    max_pixels: int = 64_000_000,
) -> WorkflowResult:
    """Execute a declarative multi-step compression and verification workflow."""
    validate_workflow_steps(steps)
    t0 = time.perf_counter()

    current_bytes = raw_bytes
    master_result: CompressionResult | None = None
    audit_dict: dict[str, Any] | None = None
    variants: list[WorkflowVariant] = []
    reports: list[dict[str, Any]] = []
    width = 0
    height = 0

    for idx, step in enumerate(steps):
        st0 = time.perf_counter()
        stype = step["type"]

        if stype == "validate":
            v = validate_and_decode_png(
                current_bytes,
                max_file_bytes=int(step.get("max_file_bytes", max_file_bytes)),
                max_width=int(step.get("max_width", max_width)),
                max_height=int(step.get("max_height", max_height)),
                max_pixels=int(step.get("max_pixels", max_pixels)),
            )
            width, height = v.ihdr.width, v.ihdr.height
            reports.append(
                {
                    "index": idx,
                    "type": "validate",
                    "status": "ok",
                    "width": width,
                    "height": height,
                    "size_bytes": len(current_bytes),
                    "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                }
            )

        elif stype == "compress":
            preset = str(step.get("preset", "balanced"))
            qt = step.get("quality_target")
            mode = step.get("mode")
            if qt is not None and mode is None and preset != "forensic":
                mode = "lossy"
            opts = CompressionOptions(
                mode=mode,  # type: ignore[arg-type]
                preset=preset,  # type: ignore[arg-type]
                quality_target=float(qt) if qt is not None else None,
                keep_metadata=step.get("keep_metadata", "none"),
                max_colors=int(step.get("max_colors", 256)),
                dithering=float(step["dithering"]) if step.get("dithering") is not None else None,
                keep_interlaced=bool(step.get("keep_interlaced", False)),
                max_file_bytes=max_file_bytes,
                max_width=max_width,
                max_height=max_height,
                max_pixels=max_pixels,
            )
            master_result = compress_png(current_bytes, opts)
            current_bytes = master_result.output_bytes
            width, height = master_result.width, master_result.height
            audit_dict = master_result.audit_receipt.to_dict() if master_result.audit_receipt else None
            reports.append(
                {
                    "index": idx,
                    "type": "compress",
                    "status": "ok",
                    "preset": master_result.preset,
                    "mode": master_result.mode,
                    "original_size": master_result.original_size,
                    "compressed_size": master_result.compressed_size,
                    "savings_percent": master_result.savings_percent,
                    "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                }
            )

        elif stype == "assert_quality":
            if master_result is None or audit_dict is None:
                raise WorkflowError(f"Step {idx}: assert_quality requires a preceding compress step")
            checks: dict[str, Any] = {}
            if step.get("bit_exact") is True:
                if not master_result.bit_exact:
                    raise WorkflowError("Quality gate failed: image is not bit-exact")
                checks["bit_exact"] = True
            if "min_ssim" in step:
                floor = float(step["min_ssim"])
                if master_result.quality_score < floor:
                    raise WorkflowError(
                        f"Quality gate failed: SSIM {master_result.quality_score} < {floor}"
                    )
                checks["min_ssim"] = floor
            if "min_ms_ssim" in step:
                floor = float(step["min_ms_ssim"])
                actual = float(audit_dict.get("ms_ssim", 1.0))
                if actual < floor:
                    raise WorkflowError(f"Quality gate failed: MS-SSIM {actual} < {floor}")
                checks["min_ms_ssim"] = floor
            if "max_delta_e_mean" in step:
                ceil = float(step["max_delta_e_mean"])
                actual = float(audit_dict.get("delta_e_mean", 0.0))
                if actual > ceil:
                    raise WorkflowError(f"Quality gate failed: delta_e_mean {actual} > {ceil}")
                checks["max_delta_e_mean"] = ceil
            if "max_delta_e_p95" in step:
                ceil = float(step["max_delta_e_p95"])
                actual = float(audit_dict.get("delta_e_p95", 0.0))
                if actual > ceil:
                    raise WorkflowError(f"Quality gate failed: delta_e_p95 {actual} > {ceil}")
                checks["max_delta_e_p95"] = ceil
            reports.append(
                {
                    "index": idx,
                    "type": "assert_quality",
                    "status": "passed",
                    "checks": checks,
                    "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                }
            )

        elif stype == "emit_variant":
            fmt = str(step.get("format", "webp")).lower()
            quality = int(step.get("quality", 85))
            only_if_smaller = bool(step.get("only_if_smaller", True))
            enc = _encode_variant(current_bytes, fmt, quality)
            if enc is None:
                reports.append(
                    {
                        "index": idx,
                        "type": "emit_variant",
                        "format": fmt,
                        "status": "skipped",
                        "reason": f"Encoder unavailable for {fmt}",
                        "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                    }
                )
            else:
                vbytes, vmime = enc
                smaller = len(vbytes) < len(current_bytes)
                if only_if_smaller and not smaller and fmt != "png":
                    reports.append(
                        {
                            "index": idx,
                            "type": "emit_variant",
                            "format": fmt,
                            "status": "skipped",
                            "reason": "variant_not_smaller_than_master",
                            "candidate_size": len(vbytes),
                            "master_size": len(current_bytes),
                            "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                        }
                    )
                else:
                    variants.append(
                        WorkflowVariant(
                            format=fmt,
                            mime_type=vmime,
                            data=vbytes,
                            size_bytes=len(vbytes),
                            smaller_than_master=smaller,
                        )
                    )
                    reports.append(
                        {
                            "index": idx,
                            "type": "emit_variant",
                            "format": fmt,
                            "status": "emitted",
                            "size_bytes": len(vbytes),
                            "smaller_than_master": smaller,
                            "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                        }
                    )

        elif stype == "audit":
            if audit_dict is None:
                # Validate-only workflow fallback check
                try:
                    v = validate_and_decode_png(
                        current_bytes,
                        max_file_bytes=max_file_bytes,
                        max_width=max_width,
                        max_height=max_height,
                        max_pixels=max_pixels,
                    )
                    width, height = v.ihdr.width, v.ihdr.height
                except PNGValidationError as exc:
                    raise WorkflowError(exc.message) from exc
            reports.append(
                {
                    "index": idx,
                    "type": "audit",
                    "status": "ok",
                    "has_receipt": audit_dict is not None,
                    "duration_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                }
            )

    return WorkflowResult(
        master_bytes=current_bytes,
        master_result=master_result,
        audit_receipt=audit_dict,
        variants=variants,
        step_reports=reports,
        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        width=width,
        height=height,
    )
