"""Stage 6: Vectorized PNG scanline filtering and adaptive filter selection heuristics."""

from __future__ import annotations

import zlib

import numpy as np


def _paeth_vec(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized Paeth predictor over uint8 arrays (promoted to int16)."""
    a16 = a.astype(np.int16)
    b16 = b.astype(np.int16)
    c16 = c.astype(np.int16)
    p = a16 + b16 - c16
    pa = np.abs(p - a16)
    pb = np.abs(p - b16)
    pc = np.abs(p - c16)
    out = np.where((pa <= pb) & (pa <= pc), a16, np.where(pb <= pc, b16, c16))
    return out.astype(np.uint8)


def compute_all_filters(rows: np.ndarray, bpp: int) -> np.ndarray:
    """Compute PNG filters 0..4 for all rows simultaneously.

    Returns an array of shape (5, H, W_bytes), dtype=uint8.
    """
    rows = np.ascontiguousarray(rows, dtype=np.uint8)
    h, w_bytes = rows.shape

    left = np.zeros_like(rows)
    if w_bytes > bpp:
        left[:, bpp:] = rows[:, :-bpp]

    up = np.zeros_like(rows)
    if h > 1:
        up[1:, :] = rows[:-1, :]

    up_left = np.zeros_like(rows)
    if h > 1 and w_bytes > bpp:
        up_left[1:, bpp:] = rows[:-1, :-bpp]

    f0 = rows
    f1 = (rows.astype(np.int16) - left.astype(np.int16)).astype(np.uint8)
    f2 = (rows.astype(np.int16) - up.astype(np.int16)).astype(np.uint8)
    avg = ((left.astype(np.uint16) + up.astype(np.uint16)) >> 1).astype(np.int16)
    f3 = (rows.astype(np.int16) - avg).astype(np.uint8)
    f4 = (rows.astype(np.int16) - _paeth_vec(left, up, up_left).astype(np.int16)).astype(np.uint8)

    return np.stack([f0, f1, f2, f3, f4], axis=0)


def _assemble_filtered_stream(filters: np.ndarray, choices: np.ndarray) -> bytes:
    """Interleave per-row filter byte with selected filtered scanline bytes."""
    h, w_bytes = filters.shape[1], filters.shape[2]
    row_indices = np.arange(h)
    selected = filters[choices, row_indices, :]  # (H, W_bytes)
    out = np.empty((h, 1 + w_bytes), dtype=np.uint8)
    out[:, 0] = choices.astype(np.uint8)
    out[:, 1:] = selected
    return out.tobytes()


def _heuristic_min_sum(filters: np.ndarray) -> np.ndarray:
    """MinSum: minimize sum of absolute signed byte residuals per row."""
    signed = filters.view(np.int8).astype(np.int32)
    scores = np.abs(signed).sum(axis=2)  # (5, H)
    return np.argmin(scores, axis=0)


def _heuristic_entropy(filters: np.ndarray) -> np.ndarray:
    """Entropy: minimize per-row Shannon byte entropy."""
    n_filters, h, w_bytes = filters.shape
    scores = np.empty((n_filters, h), dtype=np.float64)
    inv_n = 1.0 / max(1, w_bytes)
    for y in range(h):
        for f in range(n_filters):
            counts = np.bincount(filters[f, y], minlength=256)
            nz = counts[counts > 0]
            probs = nz * inv_n
            scores[f, y] = -float(np.sum(probs * np.log2(probs)))
    return np.argmin(scores, axis=0)


def _heuristic_bigrams(filters: np.ndarray, entropy_weighted: bool = False) -> np.ndarray:
    """Bigrams / BigEnt: minimize distinct 2-byte bigrams (or bigram Shannon entropy) per row."""
    n_filters, h, w_bytes = filters.shape
    if w_bytes < 2:
        return _heuristic_min_sum(filters)

    # Encode adjacent byte pairs into uint16 codes: (b[i] << 8) | b[i+1]
    hi = filters[:, :, :-1].astype(np.uint16) << 8
    lo = filters[:, :, 1:].astype(np.uint16)
    bigrams = hi | lo  # (5, H, W_bytes - 1)
    n_pairs = float(w_bytes - 1)

    scores = np.empty((n_filters, h), dtype=np.float64)
    for y in range(h):
        for f in range(n_filters):
            _, counts = np.unique(bigrams[f, y], return_counts=True)
            if entropy_weighted:
                probs = counts / n_pairs
                scores[f, y] = -float(np.sum(probs * np.log2(probs)))
            else:
                scores[f, y] = float(len(counts))
    return np.argmin(scores, axis=0)


def _heuristic_brute(filters: np.ndarray, max_raw_bytes: int = 131_072) -> np.ndarray | None:
    """Incremental per-row brute-force filter search using live zlib compressor state."""
    n_filters, h, w_bytes = filters.shape
    if h * w_bytes > max_raw_bytes:
        return None

    choices = np.empty(h, dtype=np.int64)
    comp = zlib.compressobj(level=6, strategy=zlib.Z_FILTERED, wbits=15, memLevel=9)
    for y in range(h):
        best_f = 0
        best_len = 1 << 60
        for f in range(n_filters):
            row_bytes = bytes((f,)) + filters[f, y].tobytes()
            probe = comp.copy()
            trial_len = len(probe.compress(row_bytes)) + len(probe.flush(zlib.Z_SYNC_FLUSH))
            if trial_len < best_len:
                best_len = trial_len
                best_f = f
        choices[y] = best_f
        comp.compress(bytes((best_f,)) + filters[best_f, y].tobytes())
    return choices


def generate_filtered_candidates(
    rows: np.ndarray,
    bpp: int,
    *,
    is_indexed: bool = False,
    mode: str = "balanced",
) -> list[tuple[str, bytes]]:
    """Generate candidate filtered PNG IDAT raw streams for the requested effort mode."""
    filters = compute_all_filters(rows, bpp)
    h = rows.shape[0]
    candidates: list[tuple[str, bytes]] = []

    if mode == "fast":
        if is_indexed:
            choices_list = [
                ("none", np.zeros(h, dtype=np.int64)),
                ("minsum", _heuristic_min_sum(filters)),
            ]
        else:
            choices_list = [
                ("none", np.zeros(h, dtype=np.int64)),
                ("paeth", np.full(h, 4, dtype=np.int64)),
                ("minsum", _heuristic_min_sum(filters)),
            ]
    else:
        names = ("none", "sub", "up", "average", "paeth")
        choices_list = [(names[f], np.full(h, f, dtype=np.int64)) for f in range(5)]
        choices_list.append(("minsum", _heuristic_min_sum(filters)))
        choices_list.append(("entropy", _heuristic_entropy(filters)))
        choices_list.append(("bigrams", _heuristic_bigrams(filters, entropy_weighted=False)))
        choices_list.append(("bigent", _heuristic_bigrams(filters, entropy_weighted=True)))
        if mode == "max":
            brute_choices = _heuristic_brute(filters)
            if brute_choices is not None:
                choices_list.append(("brute", brute_choices))

    seen: set[bytes] = set()
    for name, choices in choices_list:
        raw = _assemble_filtered_stream(filters, choices)
        if raw not in seen:
            seen.add(raw)
            candidates.append((name, raw))
    return candidates
