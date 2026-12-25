"""Unit tests for PNG chunk parsing, filtering, merging, and validation/bomb defense."""

from __future__ import annotations

import io
import struct
import zlib

import pytest
from PIL import Image

from pngc.engine.png_chunks import (
    PNG_SIGNATURE,
    IHDRInfo,
    PNGFormatError,
    assemble_png,
    filter_ancillary_chunks,
    make_chunk,
    merge_idat_chunks,
    parse_ihdr,
    parse_png_chunks,
)
from pngc.engine.validator import PNGValidationError, validate_and_decode_png


def _make_sample_png(width: int = 8, height: int = 8, mode: str = "RGBA") -> bytes:
    img = Image.new(mode, (width, height), (12, 34, 56, 255) if "A" in mode else (12, 34, 56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_chunk_parse_filter_and_idat_merge() -> None:
    base = _make_sample_png()
    chunks = parse_png_chunks(base)
    ihdr = parse_ihdr(chunks[0].data)
    assert ihdr.width == 8 and ihdr.height == 8

    # Inject metadata + color chunks + split IDAT into 2 chunks
    idat = next(c for c in chunks if c.chunk_type == b"IDAT")
    split = len(idat.data) // 2
    injected = [
        chunks[0],
        make_chunk(b"gAMA", struct.pack(">I", 45455)),
        make_chunk(b"tEXt", b"Software\x00UnitTest"),
        make_chunk(b"eXIf", b"Exif\x00\x00test"),
        make_chunk(b"IDAT", idat.data[:split]),
        make_chunk(b"IDAT", idat.data[split:]),
        make_chunk(b"IEND", b""),
    ]
    merged = merge_idat_chunks(injected)
    assert sum(1 for c in merged if c.chunk_type == b"IDAT") == 1

    assert filter_ancillary_chunks(injected, keep_metadata="none") == []
    color_only = filter_ancillary_chunks(injected, keep_metadata="color")
    assert [c.chunk_type for c in color_only] == [b"gAMA"]
    all_anc = filter_ancillary_chunks(injected, keep_metadata=True)
    assert [c.chunk_type for c in all_anc] == [b"gAMA", b"tEXt", b"eXIf"]

    rebuilt = assemble_png(ihdr, idat.data, ancillary_chunks=color_only)
    validated = validate_and_decode_png(rebuilt)
    assert validated.ihdr.width == 8


def test_validator_rejects_bad_magic_and_corrupt_crc() -> None:
    with pytest.raises(PNGValidationError) as exc:
        validate_and_decode_png(b"\xff\xd8\xff\xe0not-a-png")
    assert exc.value.code == "invalid_magic"

    with pytest.raises(PNGValidationError) as exc2:
        validate_and_decode_png(b"")
    assert exc2.value.code == "empty_input"

    raw = bytearray(_make_sample_png())
    raw[-5] ^= 0xFF  # corrupt IEND CRC
    with pytest.raises(PNGValidationError) as exc3:
        validate_and_decode_png(bytes(raw))
    assert exc3.value.code == "corrupt_png"


def test_validator_rejects_decompression_bombs() -> None:
    # 1. Oversized IHDR dimensions
    ihdr = IHDRInfo(50000, 50000, 8, 6, 0, 0, 0)
    fake = assemble_png(ihdr, zlib.compress(b"\x00" * 16))
    with pytest.raises(PNGValidationError) as exc:
        validate_and_decode_png(fake, max_width=16384, max_height=16384, max_pixels=64_000_000)
    assert exc.value.code == "decompression_bomb"

    # 2. 1x1 IHDR claiming 1x1 pixel, but zlib IDAT inflates to 10 MiB (zlib bomb)
    bomb_ihdr = IHDRInfo(1, 1, 8, 6, 0, 0, 0)
    bomb_idat = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
    bomb_png = assemble_png(bomb_ihdr, bomb_idat)
    with pytest.raises(PNGValidationError) as exc2:
        validate_and_decode_png(bomb_png)
    assert exc2.value.code == "decompression_bomb"

    # 3. File size cap
    with pytest.raises(PNGValidationError) as exc3:
        validate_and_decode_png(_make_sample_png(), max_file_bytes=10)
    assert exc3.value.code == "file_too_large"


def test_parse_ihdr_rejects_invalid_combinations() -> None:
    bad = struct.pack(">IIBBBBB", 10, 10, 4, 6, 0, 0, 0)  # 4-bit RGBA is invalid in PNG spec
    with pytest.raises(PNGFormatError):
        parse_ihdr(bad)
    assert PNG_SIGNATURE.startswith(b"\x89PNG")
