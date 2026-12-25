"""Unit tests for Adam7 decoding, alpha zeroing, and color/bit-depth reduction."""

from __future__ import annotations

import io
import zlib

import numpy as np
from PIL import Image

from pngc.engine.color_reduce import reduce_color_and_depth, zero_transparent_rgb
from pngc.engine.interlacing import decode_png_to_rgba_array, split_adam7_passes
from pngc.engine.png_chunks import IHDRInfo, assemble_png, parse_ihdr, parse_png_chunks


def _encode_raw_16bit_rgba(arr16: np.ndarray) -> bytes:
    h, w, _ = arr16.shape
    be = arr16.astype(">u2").view(np.uint8).reshape(h, w * 4 * 2)
    rows = b"".join(b"\x00" + be[y].tobytes() for y in range(h))
    return assemble_png(IHDRInfo(w, h, 16, 6, 0, 0, 0), zlib.compress(rows))


def test_zero_transparent_rgb() -> None:
    rgba = np.array(
        [[[200, 100, 50, 0], [10, 20, 30, 128], [255, 255, 255, 255]]],
        dtype=np.uint8,
    )
    cleaned = zero_transparent_rgb(rgba)
    assert tuple(cleaned[0, 0]) == (0, 0, 0, 0)
    assert tuple(cleaned[0, 1]) == (10, 20, 30, 128)
    assert tuple(cleaned[0, 2]) == (255, 255, 255, 255)


def test_grayscale_1_2_4_bit_reductions() -> None:
    # 1-bit B&W
    bw = np.zeros((8, 16, 4), dtype=np.uint8)
    bw[:, :, 3] = 255
    bw[:, ::2, :3] = 255
    c1 = reduce_color_and_depth(bw)[0]
    assert c1.color_type == 0 and c1.bit_depth == 1

    # 2-bit (0, 85, 170, 255)
    g2 = np.zeros((8, 16, 4), dtype=np.uint8)
    g2[:, :, 3] = 255
    vals2 = [0, 85, 170, 255]
    for x in range(16):
        g2[:, x, :3] = vals2[x % 4]
    c2 = reduce_color_and_depth(g2)[0]
    assert c2.color_type == 0 and c2.bit_depth == 2

    # 4-bit (multiples of 17)
    g4 = np.zeros((8, 16, 4), dtype=np.uint8)
    g4[:, :, 3] = 255
    for x in range(16):
        g4[:, x, :3] = x * 17
    c4 = reduce_color_and_depth(g4)[0]
    assert c4.color_type == 0 and c4.bit_depth == 4


def test_rgba_to_rgb_and_indexed_with_trns() -> None:
    # >256 opaque RGB colors -> color_type 2
    x = np.arange(32, dtype=np.uint8)
    xx, yy = np.meshgrid(x, x)
    rgb = np.zeros((32, 32, 4), dtype=np.uint8)
    rgb[:, :, 0] = xx * 8
    rgb[:, :, 1] = yy * 8
    rgb[:, :, 2] = (xx + yy) * 4
    rgb[:, :, 3] = 255
    c_rgb = reduce_color_and_depth(rgb)[0]
    assert c_rgb.color_type == 2 and c_rgb.bit_depth == 8

    # <= 4 colors with alpha -> 2-bit indexed with tRNS
    pal_img = np.zeros((16, 16, 4), dtype=np.uint8)
    pal_img[:8, :8] = (255, 0, 0, 255)
    pal_img[:8, 8:] = (0, 255, 0, 128)
    pal_img[8:, :8] = (0, 0, 255, 0)
    pal_img[8:, 8:] = (255, 255, 0, 255)
    c_pal = reduce_color_and_depth(pal_img)[0]
    assert c_pal.color_type == 3
    assert c_pal.bit_depth == 2
    assert c_pal.trns_data is not None
    assert len(c_pal.trns_data) == 2  # only the 2 non-opaque entries before opaque ones


def test_16bit_decode_and_reduction() -> None:
    arr16 = np.zeros((4, 4, 4), dtype=np.uint16)
    arr16[:, :, 0] = 0x1234
    arr16[:, :, 1] = 0x5678
    arr16[:, :, 2] = 0x9ABC
    arr16[:, :, 3] = 65535
    raw_png = _encode_raw_16bit_rgba(arr16)
    chunks = parse_png_chunks(raw_png)
    ihdr = parse_ihdr(chunks[0].data)
    decoded, bd = decode_png_to_rgba_array(raw_png, chunks, ihdr)
    assert bd == 16
    assert np.array_equal(decoded, arr16)

    reduced = reduce_color_and_depth(decoded)[0]
    assert reduced.bit_depth == 16 and reduced.color_type == 2  # dropped opaque alpha

    # 16-bit where hi == lo -> lossless reduction to 8-bit
    arr_exact8 = (np.full((4, 4, 4), 0x8080, dtype=np.uint16))
    arr_exact8[:, :, 3] = 65535
    red8 = reduce_color_and_depth(arr_exact8)[0]
    assert red8.bit_depth == 8


def test_adam7_interlaced_decode() -> None:
    arr = np.random.default_rng(42).integers(0, 256, size=(17, 19, 4), dtype=np.uint8)
    passes = split_adam7_passes(arr, 8, 4)
    raw_parts = []
    for pw, ph, sub in passes:
        flat = sub.reshape(ph, pw * 4)
        for y in range(ph):
            raw_parts.append(b"\x00" + flat[y].tobytes())
    raw = assemble_png(IHDRInfo(19, 17, 8, 6, 0, 0, 1), zlib.compress(b"".join(raw_parts)))
    chunks = parse_png_chunks(raw)
    ihdr = parse_ihdr(chunks[0].data)
    assert ihdr.interlace_method == 1
    decoded, bd = decode_png_to_rgba_array(raw, chunks, ihdr)
    assert bd == 8
    assert np.array_equal(decoded, arr)
