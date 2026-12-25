"""Unit tests for Stage 6 (PNG filters & heuristics) and Stage 7 (DEFLATE strategies)."""

from __future__ import annotations

import zlib

import numpy as np

from pngc.engine.entropy import compress_idat
from pngc.engine.filters import compute_all_filters, generate_filtered_candidates
from pngc.engine.interlacing import unfilter_scanlines


def test_all_five_filters_roundtrip() -> None:
    rng = np.random.default_rng(123)
    rows = rng.integers(0, 256, size=(24, 30 * 3), dtype=np.uint8)  # 30 RGB pixels per row
    bpp = 3
    all_f = compute_all_filters(rows, bpp)
    assert all_f.shape == (5, 24, 90)

    for f in range(5):
        stream = b"".join(bytes((f,)) + all_f[f, y].tobytes() for y in range(24))
        reconstructed = unfilter_scanlines(stream, 30, 24, 24)
        assert reconstructed == rows.tobytes()


def test_filter_heuristics_and_entropy_strategies() -> None:
    # Smooth gradient where Sub/Paeth/MinSum/Brute should crush None
    x = np.arange(64, dtype=np.uint8)
    y = np.arange(64, dtype=np.uint8)[:, None]
    grad = np.zeros((64, 64, 3), dtype=np.uint8)
    grad[:, :, 0] = (x[None, :] * 3 + y * 2) & 0xFF
    grad[:, :, 1] = (x[None, :] * 2 + y * 3) & 0xFF
    grad[:, :, 2] = (x[None, :] + y) & 0xFF
    rows = grad.reshape(64, 64 * 3)

    cands = generate_filtered_candidates(rows, bpp=3, mode="max")
    names = {name for name, _ in cands}
    # Identical streams (e.g. paeth/sub/minsum on a linear gradient) are deduplicated
    assert "none" in names
    assert len(cands) >= 3

    none_raw = dict(cands)["none"]
    none_size = len(zlib.compress(none_raw, level=9))

    best_size = min(len(compress_idat(raw, preset="max").compressed) for _, raw in cands)
    assert best_size < none_size

    # Verify every candidate stream unfilters back to exact rows
    for _, raw in cands:
        assert unfilter_scanlines(raw, 64, 64, 24) == rows.tobytes()
