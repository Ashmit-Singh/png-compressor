"""9-stage PNG compression pipeline orchestrator and presets."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

from pngc import __version__
from pngc.engine.color_reduce import ReducedImage, reduce_color_and_depth
from pngc.engine.entropy import compress_idat
from pngc.engine.filters import generate_filtered_candidates
from pngc.engine.interlacing import decode_png_to_rgba_array, split_adam7_passes
from pngc.engine.metrics import evaluate_quality
from pngc.engine.png_chunks import (
    CRITICAL_CHUNKS,
    TRANSPARENCY_CHUNKS,
    Chunk,
    IHDRInfo,
    KeepMetadataMode,
    assemble_png,
    filter_ancillary_chunks,
)
from pngc.engine.quantizer import quantize_to_target
from pngc.engine.validator import PNGValidationError, validate_and_decode_png

try:
    import oxipng as _pyoxipng  # type: ignore[import-not-found]
except ImportError:
    _pyoxipng = None


PresetName = Literal[
    "fast",
    "balanced",
    "max",
    "forensic",
    "lossy-high",
    "lossy-balanced",
    "lossy-aggressive",
]
CompressionMode = Literal["lossless", "lossy"]


@dataclass(frozen=True, slots=True)
class PresetConfig:
    """Tuning parameters associated with a named preset."""

    name: PresetName
    default_mode: CompressionMode
    filter_effort: Literal["fast", "balanced", "max"]
    entropy_preset: Literal["fast", "balanced", "max"]
    zopfli_iterations: int
    default_quality_target: float | None = None


PRESETS: dict[str, PresetConfig] = {
    "fast": PresetConfig("fast", "lossless", "fast", "fast", 0, None),
    "balanced": PresetConfig("balanced", "lossless", "balanced", "balanced", 15, None),
    "max": PresetConfig("max", "lossless", "max", "max", 100, None),
    "forensic": PresetConfig("forensic", "lossless", "balanced", "balanced", 15, None),
    "lossy-high": PresetConfig("lossy-high", "lossy", "balanced", "balanced", 15, 0.98),
    "lossy-balanced": PresetConfig("lossy-balanced", "lossy", "balanced", "balanced", 15, 0.95),
    "lossy-aggressive": PresetConfig("lossy-aggressive", "lossy", "max", "max", 50, 0.90),
}


@dataclass(frozen=True, slots=True)
class CompressionOptions:
    """User-configurable options for a compression run."""

    mode: CompressionMode | None = None
    preset: PresetName = "balanced"
    quality_target: float | None = None
    keep_metadata: KeepMetadataMode = "none"
    keep_color_chunks: bool = False
    max_colors: int = 256
    dithering: float | None = None
    keep_interlaced: bool = False
    zero_alpha_rgb: bool = True
    premultiplied_alpha: bool = True
    max_file_bytes: int = 20 * 1024 * 1024
    max_width: int = 16384
    max_height: int = 16384
    max_pixels: int = 64_000_000


@dataclass(frozen=True, slots=True)
class AuditReceipt:
    """Verifiable, deterministic provenance receipt for a compression run."""

    schema_version: str
    encoder_version: str
    timestamp_utc: str
    deterministic: bool
    input_sha256: str
    output_sha256: str
    input_pixel_sha256: str
    output_pixel_sha256: str
    pixels_bit_exact: bool
    mode: CompressionMode
    preset: str
    quality_target: float
    ssim: float
    dssim: float
    psnr: float
    ms_ssim: float
    delta_e_mean: float
    delta_e_p95: float
    original_size: int
    compressed_size: int
    savings_percent: float
    returned_original: bool
    width: int
    height: int
    input_color_type: int
    input_bit_depth: int
    output_color_type: int
    output_bit_depth: int
    chunks_preserved: tuple[str, ...]
    chunks_stripped: tuple[str, ...]
    winning_filter: str
    winning_entropy: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the audit receipt."""
        data = asdict(self)
        data["chunks_preserved"] = list(self.chunks_preserved)
        data["chunks_stripped"] = list(self.chunks_stripped)
        return data


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Final verified compression output and telemetry."""

    output_bytes: bytes
    original_size: int
    compressed_size: int
    savings_percent: float
    mode: CompressionMode
    preset: str
    quality_score: float
    dssim: float
    bit_exact: bool
    returned_original: bool
    processing_ms: float
    width: int
    height: int
    output_color_type: int
    output_bit_depth: int
    winning_filter: str
    winning_entropy: str
    audit_receipt: AuditReceipt | None = None


def _ancillary_chunk_names(chunks: list[Chunk]) -> list[str]:
    names: list[str] = []
    for c in chunks:
        if c.chunk_type not in CRITICAL_CHUNKS and c.chunk_type not in TRANSPARENCY_CHUNKS:
            names.append(c.chunk_type.decode("ascii", "replace"))
    return names


def _build_audit_receipt(
    *,
    raw_bytes: bytes,
    output_bytes: bytes,
    src_rgba: np.ndarray,
    out_rgba: np.ndarray,
    src_ihdr: IHDRInfo,
    out_ihdr: IHDRInfo,
    in_chunks: list[Chunk],
    out_chunks: list[Chunk],
    mode: CompressionMode,
    preset: str,
    quality_target: float,
    ssim: float,
    dssim: float,
    psnr: float,
    ms_ssim: float = 1.0,
    delta_e_mean: float = 0.0,
    delta_e_p95: float = 0.0,
    bit_exact: bool,
    returned_original: bool,
    winning_filter: str,
    winning_entropy: str,
) -> AuditReceipt:
    in_names = _ancillary_chunk_names(in_chunks)
    out_names = _ancillary_chunk_names(out_chunks)
    remaining = list(out_names)
    stripped: list[str] = []
    for name in in_names:
        if name in remaining:
            remaining.remove(name)
        else:
            stripped.append(name)

    orig_size = len(raw_bytes)
    comp_size = len(output_bytes)
    savings_pct = ((orig_size - comp_size) / orig_size) * 100.0 if orig_size > 0 else 0.0
    psnr_val = 999.0 if psnr == float("inf") else round(float(psnr), 4)

    return AuditReceipt(
        schema_version="1.1",
        encoder_version=__version__,
        timestamp_utc=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        deterministic=True,
        input_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        output_sha256=hashlib.sha256(output_bytes).hexdigest(),
        input_pixel_sha256=hashlib.sha256(np.ascontiguousarray(src_rgba).tobytes()).hexdigest(),
        output_pixel_sha256=hashlib.sha256(np.ascontiguousarray(out_rgba).tobytes()).hexdigest(),
        pixels_bit_exact=bit_exact,
        mode=mode,
        preset=preset,
        quality_target=round(quality_target, 6),
        ssim=round(ssim, 6),
        dssim=round(dssim, 6),
        psnr=psnr_val,
        ms_ssim=round(float(ms_ssim), 6),
        delta_e_mean=round(float(delta_e_mean), 4),
        delta_e_p95=round(float(delta_e_p95), 4),
        original_size=orig_size,
        compressed_size=comp_size,
        savings_percent=round(savings_pct, 2),
        returned_original=returned_original,
        width=out_ihdr.width,
        height=out_ihdr.height,
        input_color_type=src_ihdr.color_type,
        input_bit_depth=src_ihdr.bit_depth,
        output_color_type=out_ihdr.color_type,
        output_bit_depth=out_ihdr.bit_depth,
        chunks_preserved=tuple(out_names),
        chunks_stripped=tuple(stripped),
        winning_filter=winning_filter,
        winning_entropy=winning_entropy,
    )


def _encode_candidate_png(
    reduced: ReducedImage,
    ancillary: list[Chunk],
    *,
    filter_effort: str,
    entropy_preset: str,
    zopfli_iterations: int,
    interlace: bool,
) -> tuple[bytes, str, str]:
    """Run Stage 6 (filtering), Stage 7 (DEFLATE/IDAT merge), and Stage 8 (interlacing)."""
    ihdr = reduced.ihdr(interlace_method=1 if interlace else 0)
    bpp = max(1, (reduced.bit_depth * ihdr.channels + 7) // 8)

    if not interlace:
        filtered_cands = generate_filtered_candidates(
            reduced.packed_rows,
            bpp=bpp,
            is_indexed=(reduced.color_type == 3),
            mode=filter_effort,
        )
        # In fast/balanced mode, evaluate top filter candidates with zlib; in max mode try all
        best_png: bytes | None = None
        best_filter = "none"
        best_entropy = "zlib"
        for fname, raw_stream in filtered_cands:
            ent = compress_idat(
                raw_stream,
                preset=entropy_preset,
                zopfli_iterations=zopfli_iterations,
            )
            png_bytes = assemble_png(
                ihdr,
                ent.compressed,
                plte_data=reduced.plte_data,
                trns_data=reduced.trns_data,
                ancillary_chunks=ancillary,
            )
            if best_png is None or len(png_bytes) < len(best_png):
                best_png = png_bytes
                best_filter = fname
                best_entropy = ent.strategy
        assert best_png is not None
        return best_png, best_filter, best_entropy

    # Adam7 interlacing requested explicitly
    if reduced.bit_depth < 8:
        # Unpack sub-byte rows back to 1-byte samples per pixel, split passes, then repack per pass
        from pngc.engine.color_reduce import pack_subbyte_indices
        from pngc.engine.interlacing import _unpack_subbyte_samples

        unpacked = np.vstack(
            [
                _unpack_subbyte_samples(reduced.packed_rows[y].tobytes(), reduced.width, reduced.bit_depth)
                for y in range(reduced.height)
            ]
        )
        passes = split_adam7_passes(unpacked, reduced.bit_depth, ihdr.channels)
        pass_streams = []
        for pw, ph, sub in passes:
            packed_sub = pack_subbyte_indices(sub, reduced.bit_depth)
            fc = generate_filtered_candidates(packed_sub, bpp=1, is_indexed=(reduced.color_type == 3), mode="fast")
            pass_streams.append(fc[0][1])
    else:
        bytes_per_px = (reduced.bit_depth // 8) * ihdr.channels
        pixel_grid = reduced.packed_rows.reshape(reduced.height, reduced.width, bytes_per_px)
        passes = split_adam7_passes(pixel_grid, reduced.bit_depth, ihdr.channels)
        pass_streams = []
        for pw, ph, sub in passes:
            sub_rows = sub.reshape(ph, pw * bytes_per_px)
            fc = generate_filtered_candidates(sub_rows, bpp=bpp, is_indexed=(reduced.color_type == 3), mode="fast")
            pass_streams.append(fc[0][1])

    raw_adam7 = b"".join(pass_streams)
    ent = compress_idat(raw_adam7, preset=entropy_preset, zopfli_iterations=zopfli_iterations)
    png_bytes = assemble_png(
        ihdr,
        ent.compressed,
        plte_data=reduced.plte_data,
        trns_data=reduced.trns_data,
        ancillary_chunks=ancillary,
    )
    return png_bytes, "adam7_adaptive", ent.strategy


def compress_png(raw_bytes: bytes, options: CompressionOptions | None = None) -> CompressionResult:
    """Execute the full 9-stage PNG compression pipeline with strict verification."""
    t0 = time.perf_counter()
    opts = options or CompressionOptions()
    if opts.preset not in PRESETS:
        raise ValueError(f"Unknown preset: {opts.preset}")
    preset_cfg = PRESETS[opts.preset]

    is_forensic = opts.preset == "forensic"
    mode: CompressionMode = "lossless" if is_forensic else (opts.mode or preset_cfg.default_mode)
    effective_keep_metadata: KeepMetadataMode = "all" if is_forensic else opts.keep_metadata
    effective_zero_alpha_rgb = False if is_forensic else opts.zero_alpha_rgb
    quality_target = opts.quality_target
    if mode == "lossy":
        if quality_target is None:
            quality_target = preset_cfg.default_quality_target or 0.95
        if not (0.5 <= quality_target <= 1.0):
            raise ValueError(f"quality_target must be in [0.5, 1.0], got {quality_target}")
    else:
        quality_target = 1.0

    # Stage 1: Validate & decode (rejects bad magic, corrupt CRCs, decompression bombs)
    validated = validate_and_decode_png(
        raw_bytes,
        max_file_bytes=opts.max_file_bytes,
        max_width=opts.max_width,
        max_height=opts.max_height,
        max_pixels=opts.max_pixels,
    )
    src_rgba, src_bit_depth = decode_png_to_rgba_array(
        raw_bytes,
        validated.chunks,
        validated.ihdr,
        image=validated.image,
    )

    # Stage 2: Metadata chunk filtering
    ancillary = filter_ancillary_chunks(
        validated.chunks,
        keep_metadata=effective_keep_metadata,
        keep_color_chunks=opts.keep_color_chunks,
    )

    # Stage 3 & 4 (Lossless reduction candidates)
    lossless_candidates = reduce_color_and_depth(src_rgba, zero_alpha_rgb=effective_zero_alpha_rgb)

    best_bytes: bytes | None = None
    best_filter = "none"
    best_entropy = "zlib"
    best_ihdr: IHDRInfo = validated.ihdr
    actual_mode: CompressionMode = mode

    if mode == "lossy":
        # Stage 5: Perceptual palette quantization bounded by SSIM >= quality_target
        max_c = max(2, min(256, opts.max_colors))
        # Check multiple (color_budget, dithering) candidates if adaptive, and pick smallest encoded PNG
        q_res = quantize_to_target(
            src_rgba,
            quality_target=quality_target,
            max_colors=max_c,
            dithering=opts.dithering,
            premultiplied_alpha=opts.premultiplied_alpha,
        )
        if q_res is not None:
            # Also evaluate lossless candidates? Only encode lossy first; compare if smaller
            cand_png, fname, ename = _encode_candidate_png(
                q_res.reduced,
                ancillary,
                filter_effort=preset_cfg.filter_effort,
                entropy_preset=preset_cfg.entropy_preset,
                zopfli_iterations=preset_cfg.zopfli_iterations,
                interlace=opts.keep_interlaced,
            )
            best_bytes = cand_png
            best_filter = fname
            best_entropy = ename
            best_ihdr = q_res.reduced.ihdr(1 if opts.keep_interlaced else 0)
        else:
            # Quality target unattainable via quantization -> fall back to lossless so floor is never violated
            actual_mode = "lossless"

    # Encode lossless candidates (always check top lossless candidate so lossy never loses to lossless in BOTH size and quality)
    if best_bytes is None or actual_mode == "lossless":
        max_lossless_cands = 1 if preset_cfg.filter_effort == "fast" else len(lossless_candidates)
    else:
        max_lossless_cands = 1

    for cand_red in lossless_candidates[:max_lossless_cands]:
        cand_png, fname, ename = _encode_candidate_png(
            cand_red,
            ancillary,
            filter_effort=preset_cfg.filter_effort,
            entropy_preset=preset_cfg.entropy_preset,
            zopfli_iterations=preset_cfg.zopfli_iterations,
            interlace=opts.keep_interlaced,
        )
        if best_bytes is None or len(cand_png) <= len(best_bytes):
            best_bytes = cand_png
            best_filter = fname
            best_entropy = ename
            best_ihdr = cand_red.ihdr(1 if opts.keep_interlaced else 0)
            actual_mode = "lossless"

    if actual_mode == "lossless":
        # Optional native oxipng pass when installed in environment/Docker
        # Skip for forensic preset to guarantee exact ancillary chunk preservation & transparent RGB bytes.
        if _pyoxipng is not None and not opts.keep_interlaced and not is_forensic and best_bytes is not None:
            try:
                oxi_level = 2 if opts.preset == "fast" else (4 if opts.preset == "balanced" else 6)
                strip_arg = (
                    _pyoxipng.StripChunks.none()
                    if ancillary
                    else _pyoxipng.StripChunks.safe()
                )
                oxi_out = _pyoxipng.optimize_from_memory(
                    best_bytes,
                    level=oxi_level,
                    strip=strip_arg,
                    deflate=_pyoxipng.Deflaters.zopfli(preset_cfg.zopfli_iterations)
                    if preset_cfg.zopfli_iterations > 0
                    else _pyoxipng.Deflaters.libdeflater(12),
                )
                if len(oxi_out) < len(best_bytes):
                    best_bytes = oxi_out
                    best_filter = "oxipng"
                    best_entropy = "oxipng"
            except Exception:
                pass  # Native accelerator fallback silently yields to verified pure-Python output

    assert best_bytes is not None

    # Stage 9: Final verification on decoded output
    orig_size = len(raw_bytes)
    if len(best_bytes) >= orig_size:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        receipt = _build_audit_receipt(
            raw_bytes=raw_bytes,
            output_bytes=raw_bytes,
            src_rgba=src_rgba,
            out_rgba=src_rgba,
            src_ihdr=validated.ihdr,
            out_ihdr=validated.ihdr,
            in_chunks=validated.chunks,
            out_chunks=validated.chunks,
            mode="lossless",
            preset=opts.preset,
            quality_target=1.0,
            ssim=1.0,
            dssim=0.0,
            psnr=float("inf"),
            bit_exact=True,
            returned_original=True,
            winning_filter="original",
            winning_entropy="original",
        )
        return CompressionResult(
            output_bytes=raw_bytes,
            original_size=orig_size,
            compressed_size=orig_size,
            savings_percent=0.0,
            mode="lossless",
            preset=opts.preset,
            quality_score=1.0,
            dssim=0.0,
            bit_exact=True,
            returned_original=True,
            processing_ms=round(elapsed_ms, 2),
            width=validated.ihdr.width,
            height=validated.ihdr.height,
            output_color_type=validated.ihdr.color_type,
            output_bit_depth=validated.ihdr.bit_depth,
            winning_filter="original",
            winning_entropy="original",
            audit_receipt=receipt,
        )

    redecoded = validate_and_decode_png(
        best_bytes,
        max_file_bytes=opts.max_file_bytes,
        max_width=opts.max_width,
        max_height=opts.max_height,
        max_pixels=opts.max_pixels,
    )
    out_rgba, _ = decode_png_to_rgba_array(
        best_bytes,
        redecoded.chunks,
        redecoded.ihdr,
        image=redecoded.image,
    )
    qreport = evaluate_quality(
        src_rgba,
        out_rgba,
        ignore_transparent_rgb=effective_zero_alpha_rgb,
    )

    if actual_mode == "lossless" and not qreport.bit_exact:
        raise PNGValidationError(
            "verification_failed",
            "Lossless verification failed: decoded output does not match source pixels",
        )
    if actual_mode == "lossy" and qreport.ssim < quality_target:
        # Safety net: fall back to lossless if re-decoded verification dips below target
        return compress_png(
            raw_bytes,
            CompressionOptions(
                mode="lossless",
                preset="balanced",
                keep_metadata=effective_keep_metadata,
                keep_color_chunks=opts.keep_color_chunks,
                keep_interlaced=opts.keep_interlaced,
                zero_alpha_rgb=effective_zero_alpha_rgb,
                max_file_bytes=opts.max_file_bytes,
                max_width=opts.max_width,
                max_height=opts.max_height,
                max_pixels=opts.max_pixels,
            ),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    comp_size = len(best_bytes)
    savings_pct = ((orig_size - comp_size) / orig_size) * 100.0
    receipt = _build_audit_receipt(
        raw_bytes=raw_bytes,
        output_bytes=best_bytes,
        src_rgba=src_rgba,
        out_rgba=out_rgba,
        src_ihdr=validated.ihdr,
        out_ihdr=redecoded.ihdr,
        in_chunks=validated.chunks,
        out_chunks=redecoded.chunks,
        mode=actual_mode,
        preset=opts.preset,
        quality_target=quality_target,
        ssim=qreport.ssim,
        dssim=qreport.dssim,
        psnr=qreport.psnr,
        ms_ssim=qreport.ms_ssim,
        delta_e_mean=qreport.delta_e_mean,
        delta_e_p95=qreport.delta_e_p95,
        bit_exact=qreport.bit_exact,
        returned_original=False,
        winning_filter=best_filter,
        winning_entropy=best_entropy,
    )
    return CompressionResult(
        output_bytes=best_bytes,
        original_size=orig_size,
        compressed_size=comp_size,
        savings_percent=round(savings_pct, 2),
        mode=actual_mode,
        preset=opts.preset,
        quality_score=round(qreport.ssim, 6),
        dssim=round(qreport.dssim, 6),
        bit_exact=qreport.bit_exact,
        returned_original=False,
        processing_ms=round(elapsed_ms, 2),
        width=redecoded.ihdr.width,
        height=redecoded.ihdr.height,
        output_color_type=redecoded.ihdr.color_type,
        output_bit_depth=redecoded.ihdr.bit_depth,
        winning_filter=best_filter,
        winning_entropy=best_entropy,
        audit_receipt=receipt,
    )
