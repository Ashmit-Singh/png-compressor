"""Deterministic synthetic PNG test corpus covering diverse image categories."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
from PIL import Image, PngImagePlugin

from pngc.engine.interlacing import split_adam7_passes
from pngc.engine.png_chunks import IHDRInfo, assemble_png, make_chunk


def _pil_to_png_bytes(img: Image.Image, **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", **save_kwargs)
    return buf.getvalue()


def gen_photo_like(w: int = 160, h: int = 120) -> bytes:
    x = np.linspace(0, 3.0 * np.pi, w, dtype=np.float32)
    y = np.linspace(0, 3.0 * np.pi, h, dtype=np.float32)[:, None]
    rng = np.random.default_rng(7)
    base = 125 + 65 * np.sin(x[None, :] * 0.7 + y * 0.4)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(base + 25 * np.cos(y) + rng.normal(0, 2.5, (h, w)), 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(base + 15 * np.sin(x[None, :]) + rng.normal(0, 2.0, (h, w)), 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(base - 20 * np.cos(y * 0.5) + rng.normal(0, 2.5, (h, w)), 0, 255).astype(np.uint8)
    # Save uncompressed/low-zlib + metadata so compressor has real work to do
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Software", "CorpusGenerator-v1" * 10)
    pnginfo.add_itxt("Comment", "Synthetic photo benchmark sample" * 5)
    return _pil_to_png_bytes(Image.fromarray(rgb), compress_level=1, pnginfo=pnginfo)


def gen_screenshot_ui(w: int = 200, h: int = 150) -> bytes:
    rgba = np.full((h, w, 4), (245, 247, 250, 255), dtype=np.uint8)  # opaque stored as RGBA
    rgba[:28, :] = (24, 34, 56, 255)
    rgba[36:130, 12:188] = (255, 255, 255, 255)
    rgba[48:64, 24:120] = (37, 99, 235, 255)
    rgba[76:84, 24:170] = (100, 116, 139, 255)
    rgba[92:100, 24:150] = (148, 163, 184, 255)
    rgba[108:120, 24:90] = (16, 185, 129, 255)
    return _pil_to_png_bytes(Image.fromarray(rgba), compress_level=3)


def gen_icon_transparent(w: int = 64, h: int = 64) -> bytes:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Dirty RGB inside transparent pixels (classic exporter bloat!)
    rgba[:, :, :3] = 173
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    inside = dist <= 24
    rgba[inside] = (59, 130, 246, 255)
    ring = (dist > 22) & (dist <= 25)
    rgba[ring] = (59, 130, 246, 160)
    inner = dist <= 12
    rgba[inner] = (255, 255, 255, 255)
    return _pil_to_png_bytes(Image.fromarray(rgba), compress_level=4)


def gen_pixel_art(w: int = 64, h: int = 64) -> bytes:
    palette = [
        (0, 0, 0, 0),
        (30, 30, 46, 255),
        (243, 139, 168, 255),
        (166, 227, 161, 255),
        (137, 180, 250, 255),
        (249, 226, 175, 255),
    ]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            idx = ((x // 4) + (y // 4) * 2) % len(palette)
            rgba[y : y + 4, x : x + 4] = palette[idx]
    return _pil_to_png_bytes(Image.fromarray(rgba), compress_level=4)


def gen_gradient(w: int = 128, h: int = 128) -> bytes:
    x = np.linspace(0, 255, w, dtype=np.uint8)
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = x[None, :]
    rgb[:, :, 1] = y
    rgb[:, :, 2] = 180
    return _pil_to_png_bytes(Image.fromarray(rgb), compress_level=4)


def gen_16bit_rgba(w: int = 32, h: int = 32) -> bytes:
    arr = np.zeros((h, w, 4), dtype=np.uint16)
    x = np.linspace(0, 65535, w, dtype=np.uint16)
    y = np.linspace(0, 65535, h, dtype=np.uint16)[:, None]
    arr[:, :, 0] = x[None, :]
    arr[:, :, 1] = y
    arr[:, :, 2] = 32000
    arr[:, :, 3] = 65535
    be = arr.astype(">u2").view(np.uint8).reshape(h, w * 8)
    rows = b"".join(b"\x00" + be[row].tobytes() for row in range(h))
    return assemble_png(IHDRInfo(w, h, 16, 6, 0, 0, 0), zlib.compress(rows, level=4))


def gen_grayscale_4bit_as_rgba(w: int = 64, h: int = 64) -> bytes:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    for x in range(w):
        val = ((x // 4) % 16) * 17
        rgba[:, x, :3] = val
    return _pil_to_png_bytes(Image.fromarray(rgba), compress_level=4)


def gen_interlaced_adam7(w: int = 48, h: int = 48) -> bytes:
    rng = np.random.default_rng(99)
    arr = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    arr[:, :, 3] = 255
    passes = split_adam7_passes(arr, 8, 4)
    raw = []
    for pw, ph, sub in passes:
        flat = sub.reshape(ph, pw * 4)
        for y in range(ph):
            raw.append(b"\x00" + flat[y].tobytes())
    return assemble_png(IHDRInfo(w, h, 8, 6, 0, 0, 1), zlib.compress(b"".join(raw), level=4))


def gen_corpus() -> dict[str, bytes]:
    return {
        "photo": gen_photo_like(),
        "screenshot": gen_screenshot_ui(),
        "icon": gen_icon_transparent(),
        "pixel_art": gen_pixel_art(),
        "gradient": gen_gradient(),
        "bit16": gen_16bit_rgba(),
        "grayscale_4bit": gen_grayscale_4bit_as_rgba(),
        "interlaced": gen_interlaced_adam7(),
    }


def gen_corrupted_cases() -> dict[str, bytes]:
    valid = gen_icon_transparent(16, 16)
    bad_crc = bytearray(valid)
    bad_crc[-6] ^= 0x55
    truncated = valid[:-20]
    bad_magic = b"GIF89a" + valid[8:]
    gamma_png = valid[:-12] + make_chunk(b"gAMA", struct.pack(">I", 45455)).to_bytes() + valid[-12:]
    return {
        "bad_crc": bytes(bad_crc),
        "truncated": truncated,
        "bad_magic": bad_magic,
        "valid_with_gama": gamma_png,
    }
