"""Stage 7: Multi-strategy DEFLATE and Zopfli-class entropy coding."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

try:
    import zopfli.zlib as _zopfli_zlib  # type: ignore[import-not-found]
except ImportError:
    _zopfli_zlib = None


def has_native_zopfli() -> bool:
    """Return True if the C zopfli library is available."""
    return _zopfli_zlib is not None


@dataclass(frozen=True, slots=True)
class EntropyResult:
    """Smallest compressed IDAT payload and metadata about the winning strategy."""

    compressed: bytes
    strategy: str


def _zlib_compress_with_strategy(raw: bytes, level: int, strategy: int, mem_level: int = 9) -> bytes:
    comp = zlib.compressobj(level=level, method=zlib.DEFLATED, wbits=15, memLevel=mem_level, strategy=strategy)
    return comp.compress(raw) + comp.flush()


def compress_idat(
    raw_filtered: bytes,
    *,
    preset: str = "balanced",
    zopfli_iterations: int | None = None,
) -> EntropyResult:
    """Compress filtered PNG scanline bytes using multiple DEFLATE strategies (and Zopfli for max)."""
    best_bytes: bytes | None = None
    best_name = "zlib_default"

    if preset == "fast":
        trials = [
            ("zlib_l6_default", 6, zlib.Z_DEFAULT_STRATEGY, 8),
            ("zlib_l6_filtered", 6, zlib.Z_FILTERED, 9),
        ]
    elif preset == "balanced":
        trials = [
            ("zlib_l9_default", 9, zlib.Z_DEFAULT_STRATEGY, 9),
            ("zlib_l9_filtered", 9, zlib.Z_FILTERED, 9),
            ("zlib_l9_rle", 9, zlib.Z_RLE, 9),
            ("zlib_l9_huffman", 9, zlib.Z_HUFFMAN_ONLY, 9),
        ]
    else:  # max or thorough
        trials = [
            ("zlib_l9_default_m9", 9, zlib.Z_DEFAULT_STRATEGY, 9),
            ("zlib_l9_default_m8", 9, zlib.Z_DEFAULT_STRATEGY, 8),
            ("zlib_l9_filtered_m9", 9, zlib.Z_FILTERED, 9),
            ("zlib_l9_filtered_m8", 9, zlib.Z_FILTERED, 8),
            ("zlib_l9_rle_m9", 9, zlib.Z_RLE, 9),
            ("zlib_l9_huffman_m9", 9, zlib.Z_HUFFMAN_ONLY, 9),
            ("zlib_l9_fixed_m9", 9, zlib.Z_FIXED, 9),
        ]

    for name, level, strategy, mem_level in trials:
        cand = _zlib_compress_with_strategy(raw_filtered, level, strategy, mem_level)
        if best_bytes is None or len(cand) < len(best_bytes):
            best_bytes = cand
            best_name = name

    # Use native Zopfli when available for max (or explicit zopfli_iterations)
    iters = zopfli_iterations
    if iters is None:
        iters = 100 if preset == "max" else (15 if preset == "balanced" else 0)

    if _zopfli_zlib is not None and iters > 0:
        z_cand = _zopfli_zlib.compress(raw_filtered, numiterations=iters)
        if best_bytes is None or len(z_cand) < len(best_bytes):
            best_bytes = z_cand
            best_name = f"zopfli_{iters}"

    assert best_bytes is not None
    return EntropyResult(compressed=best_bytes, strategy=best_name)
