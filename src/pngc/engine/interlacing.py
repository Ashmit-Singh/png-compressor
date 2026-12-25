"""PNG scanline unfiltering, Adam7 de-interlacing/interlacing, and exact pixel decoding."""

from __future__ import annotations

import io
import math
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

from pngc.engine.png_chunks import Chunk, IHDRInfo

ADAM7_STARTS_X = (0, 4, 0, 2, 0, 1, 0)
ADAM7_STEPS_X = (8, 8, 4, 4, 2, 2, 1)
ADAM7_STARTS_Y = (0, 0, 4, 0, 2, 0, 1)
ADAM7_STEPS_Y = (8, 8, 8, 4, 4, 2, 2)


def paeth_predictor(a: int, b: int, c: int) -> int:
    """Standard PNG Paeth predictor."""
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def unfilter_scanlines(raw: bytes, width: int, height: int, bits_per_pixel: int) -> bytes:
    """Undo PNG scanline filtering for a single progressive image or Adam7 pass."""
    row_bytes = (width * bits_per_pixel + 7) // 8
    bpp = max(1, (bits_per_pixel + 7) // 8)
    stride = 1 + row_bytes
    expected_len = height * stride
    if len(raw) < expected_len:
        raise ValueError(f"Insufficient filtered scanline data: {len(raw)} < {expected_len}")

    out = bytearray(height * row_bytes)
    prior = bytearray(row_bytes)

    for y in range(height):
        src_row_start = y * stride
        ftype = raw[src_row_start]
        src = memoryview(raw)[src_row_start + 1 : src_row_start + stride]
        dst_start = y * row_bytes
        recon = bytearray(row_bytes)

        if ftype == 0:
            recon[:] = src
        elif ftype == 1:
            for x in range(row_bytes):
                left = recon[x - bpp] if x >= bpp else 0
                recon[x] = (src[x] + left) & 0xFF
        elif ftype == 2:
            for x in range(row_bytes):
                recon[x] = (src[x] + prior[x]) & 0xFF
        elif ftype == 3:
            for x in range(row_bytes):
                left = recon[x - bpp] if x >= bpp else 0
                recon[x] = (src[x] + ((left + prior[x]) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(row_bytes):
                left = recon[x - bpp] if x >= bpp else 0
                up = prior[x]
                up_left = prior[x - bpp] if x >= bpp else 0
                recon[x] = (src[x] + paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG scanline filter type: {ftype}")

        out[dst_start : dst_start + row_bytes] = recon
        prior = recon

    return bytes(out)


def _unpack_subbyte_samples(row: bytes, width: int, bit_depth: int) -> np.ndarray:
    """Unpack 1, 2, or 4-bit packed samples for a 1-channel row into uint8 indices/values."""
    out = np.empty(width, dtype=np.uint8)
    samples_per_byte = 8 // bit_depth
    mask = (1 << bit_depth) - 1
    idx = 0
    for b in row:
        for shift_idx in range(samples_per_byte - 1, -1, -1):
            if idx >= width:
                break
            out[idx] = (b >> (shift_idx * bit_depth)) & mask
            idx += 1
    return out


def _decode_spec_to_rgba(raw_png_bytes: bytes, chunks: list[Chunk], ihdr: IHDRInfo) -> np.ndarray:
    """Decode any valid PNG (including 16-bit and Adam7) directly via PNG spec into RGBA uint8/uint16."""
    idat_compressed = b"".join(c.data for c in chunks if c.chunk_type == b"IDAT")
    raw = zlib.decompress(idat_compressed)

    plte = next((c.data for c in chunks if c.chunk_type == b"PLTE"), None)
    trns = next((c.data for c in chunks if c.chunk_type == b"tRNS"), None)

    w, h = ihdr.width, ihdr.height
    dtype = np.uint16 if ihdr.bit_depth == 16 else np.uint8
    max_val = 65535 if ihdr.bit_depth == 16 else 255
    rgba = np.zeros((h, w, 4), dtype=dtype)

    if ihdr.interlace_method == 0:
        passes = [(0, 1, 0, 1, w, h, raw)]
    else:
        passes = []
        offset = 0
        for sx, dx, sy, dy in zip(ADAM7_STARTS_X, ADAM7_STEPS_X, ADAM7_STARTS_Y, ADAM7_STEPS_Y):
            pw = math.ceil((w - sx) / dx) if w > sx else 0
            ph = math.ceil((h - sy) / dy) if h > sy else 0
            if pw > 0 and ph > 0:
                row_bytes = (pw * ihdr.bits_per_pixel + 7) // 8
                pass_len = ph * (1 + row_bytes)
                passes.append((sx, dx, sy, dy, pw, ph, raw[offset : offset + pass_len]))
                offset += pass_len

    for sx, dx, sy, dy, pw, ph, pass_raw in passes:
        unfiltered = unfilter_scanlines(pass_raw, pw, ph, ihdr.bits_per_pixel)
        row_bytes = (pw * ihdr.bits_per_pixel + 7) // 8
        sub_rgba = np.zeros((ph, pw, 4), dtype=dtype)

        if ihdr.bit_depth == 16:
            arr = np.frombuffer(unfiltered, dtype=">u2").reshape(ph, pw, ihdr.channels)
            if ihdr.color_type == 0:  # Gray 16
                g = arr[:, :, 0]
                sub_rgba[:, :, 0] = g
                sub_rgba[:, :, 1] = g
                sub_rgba[:, :, 2] = g
                if trns and len(trns) >= 2:
                    key = int.from_bytes(trns[:2], "big")
                    sub_rgba[:, :, 3] = np.where(g == key, 0, 65535).astype(np.uint16)
                else:
                    sub_rgba[:, :, 3] = 65535
            elif ihdr.color_type == 2:  # RGB 16
                sub_rgba[:, :, :3] = arr
                if trns and len(trns) >= 6:
                    kr = int.from_bytes(trns[0:2], "big")
                    kg = int.from_bytes(trns[2:4], "big")
                    kb = int.from_bytes(trns[4:6], "big")
                    mask = (arr[:, :, 0] == kr) & (arr[:, :, 1] == kg) & (arr[:, :, 2] == kb)
                    sub_rgba[:, :, 3] = np.where(mask, 0, 65535).astype(np.uint16)
                else:
                    sub_rgba[:, :, 3] = 65535
            elif ihdr.color_type == 4:  # GrayA 16
                g = arr[:, :, 0]
                sub_rgba[:, :, 0] = g
                sub_rgba[:, :, 1] = g
                sub_rgba[:, :, 2] = g
                sub_rgba[:, :, 3] = arr[:, :, 1]
            elif ihdr.color_type == 6:  # RGBA 16
                sub_rgba[:, :, :] = arr
        else:
            if ihdr.bit_depth < 8:
                indices = np.vstack(
                    [
                        _unpack_subbyte_samples(
                            unfiltered[y * row_bytes : (y + 1) * row_bytes], pw, ihdr.bit_depth
                        )
                        for y in range(ph)
                    ]
                )
            else:
                indices = np.frombuffer(unfiltered, dtype=np.uint8).reshape(
                    ph, pw, ihdr.channels
                )

            if ihdr.color_type == 3:
                assert plte is not None
                n_pal = len(plte) // 3
                pal_rgb = np.frombuffer(plte, dtype=np.uint8).reshape(n_pal, 3)
                pal_rgba = np.full((256, 4), 255, dtype=np.uint8)
                pal_rgba[:n_pal, :3] = pal_rgb
                if trns:
                    t_arr = np.frombuffer(trns, dtype=np.uint8)
                    pal_rgba[: len(t_arr), 3] = t_arr
                idx_2d = indices if indices.ndim == 2 else indices[:, :, 0]
                sub_rgba = pal_rgba[idx_2d]
            elif ihdr.color_type == 0:
                g2d = indices if indices.ndim == 2 else indices[:, :, 0]
                if ihdr.bit_depth < 8:
                    scale = 255 // ((1 << ihdr.bit_depth) - 1)
                    g_scaled = (g2d.astype(np.uint16) * scale).astype(np.uint8)
                else:
                    g_scaled = g2d
                sub_rgba[:, :, 0] = g_scaled
                sub_rgba[:, :, 1] = g_scaled
                sub_rgba[:, :, 2] = g_scaled
                if trns and len(trns) >= 2:
                    key = int.from_bytes(trns[:2], "big")
                    sub_rgba[:, :, 3] = np.where(g2d == key, 0, 255).astype(np.uint8)
                else:
                    sub_rgba[:, :, 3] = max_val
            elif ihdr.color_type == 2:
                sub_rgba[:, :, :3] = indices
                if trns and len(trns) >= 6:
                    kr = int.from_bytes(trns[0:2], "big") & 0xFF
                    kg = int.from_bytes(trns[2:4], "big") & 0xFF
                    kb = int.from_bytes(trns[4:6], "big") & 0xFF
                    mask = (indices[:, :, 0] == kr) & (indices[:, :, 1] == kg) & (indices[:, :, 2] == kb)
                    sub_rgba[:, :, 3] = np.where(mask, 0, 255).astype(np.uint8)
                else:
                    sub_rgba[:, :, 3] = 255
            elif ihdr.color_type == 4:
                g = indices[:, :, 0]
                sub_rgba[:, :, 0] = g
                sub_rgba[:, :, 1] = g
                sub_rgba[:, :, 2] = g
                sub_rgba[:, :, 3] = indices[:, :, 1]
            elif ihdr.color_type == 6:
                sub_rgba[:, :, :] = indices

        rgba[sy::dy, sx::dx] = sub_rgba

    return rgba


def decode_png_to_rgba_array(
    raw_png_bytes: bytes,
    chunks: list[Chunk],
    ihdr: IHDRInfo,
    image: Image.Image | None = None,
) -> tuple[np.ndarray, int]:
    """Decode PNG into an RGBA NumPy array with exact bit depth (8 or 16)."""
    if ihdr.bit_depth == 16:
        return _decode_spec_to_rgba(raw_png_bytes, chunks, ihdr), 16

    # For <= 8-bit PNGs, Pillow decodes fast in C; verify tRNS for grayscale/RGB edge cases
    has_trns = any(c.chunk_type == b"tRNS" for c in chunks)
    if has_trns and ihdr.color_type in (0, 2) and ihdr.bit_depth < 8:
        return _decode_spec_to_rgba(raw_png_bytes, chunks, ihdr), 8

    pil_img = image
    if pil_img is None:
        pil_img = Image.open(io.BytesIO(raw_png_bytes), formats=("PNG",))
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
    arr = np.asarray(pil_img, dtype=np.uint8)
    return np.ascontiguousarray(arr), 8


def split_adam7_passes(
    packed_rows: np.ndarray,
    bit_depth: int,
    channels: int,
) -> list[tuple[int, int, np.ndarray]]:
    """Split a progressive pixel array (H, W, C) or (H, W) into up to 7 Adam7 sub-images."""
    h, w = packed_rows.shape[:2]
    passes: list[tuple[int, int, np.ndarray]] = []
    for sx, dx, sy, dy in zip(ADAM7_STARTS_X, ADAM7_STEPS_X, ADAM7_STARTS_Y, ADAM7_STEPS_Y):
        if w <= sx or h <= sy:
            continue
        sub = packed_rows[sy::dy, sx::dx]
        ph, pw = sub.shape[:2]
        if pw > 0 and ph > 0:
            passes.append((pw, ph, np.ascontiguousarray(sub)))
    return passes
