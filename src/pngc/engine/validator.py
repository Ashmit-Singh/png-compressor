"""PNG validation, magic-byte sniffing, and decompression bomb defense."""

from __future__ import annotations

import io
import math
import zlib
from dataclasses import dataclass

from PIL import Image

from pngc.engine.png_chunks import (
    PNG_SIGNATURE,
    Chunk,
    IHDRInfo,
    PNGFormatError,
    parse_ihdr,
    parse_png_chunks,
)


class PNGValidationError(ValueError):
    """Raised when input is not a valid PNG or violates resource limits."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(slots=True)
class ValidatedPNG:
    """Validated PNG metadata and parsed chunks prior to/with pixel decoding."""

    raw_bytes: bytes
    ihdr: IHDRInfo
    chunks: list[Chunk]
    image: Image.Image


def expected_raw_idat_size(ihdr: IHDRInfo) -> int:
    """Compute exact uncompressed IDAT byte count for progressive or Adam7 interlaced PNG."""
    if ihdr.interlace_method == 0:
        row_bits = ihdr.width * ihdr.bits_per_pixel
        row_bytes = (row_bits + 7) // 8
        return ihdr.height * (1 + row_bytes)

    # Adam7 pass dimensions
    starts_x = (0, 4, 0, 2, 0, 1, 0)
    steps_x = (8, 8, 4, 4, 2, 2, 1)
    starts_y = (0, 0, 4, 0, 2, 0, 1)
    steps_y = (8, 8, 8, 4, 4, 2, 2)
    total = 0
    for sx, dx, sy, dy in zip(starts_x, steps_x, starts_y, steps_y):
        pw = math.ceil(max(0, ihdr.width - sx) / dx) if ihdr.width > sx else 0
        ph = math.ceil(max(0, ihdr.height - sy) / dy) if ihdr.height > sy else 0
        if pw > 0 and ph > 0:
            row_bytes = (pw * ihdr.bits_per_pixel + 7) // 8
            total += ph * (1 + row_bytes)
    return total


def _bounded_idat_inflate_check(chunks: list[Chunk], ihdr: IHDRInfo, max_inflate_bytes: int) -> None:
    """Ensure compressed IDAT stream does not exceed expected or configured uncompressed size."""
    expected = expected_raw_idat_size(ihdr)
    cap = min(max_inflate_bytes, expected + 64)  # small slack for non-standard padding check
    decompressor = zlib.decompressobj()
    total_out = 0
    for chunk in chunks:
        if chunk.chunk_type != b"IDAT":
            continue
        try:
            out = decompressor.decompress(chunk.data, cap - total_out + 1)
        except zlib.error as exc:
            raise PNGValidationError("corrupt_png", f"Corrupt IDAT zlib stream: {exc}") from exc
        total_out += len(out)
        if total_out > cap or decompressor.unconsumed_tail:
            raise PNGValidationError(
                "decompression_bomb",
                f"IDAT stream inflates beyond safe limit ({cap} bytes)",
            )
    try:
        tail = decompressor.flush(cap - total_out + 1)
    except zlib.error as exc:
        raise PNGValidationError("corrupt_png", f"Corrupt IDAT zlib trailer: {exc}") from exc
    total_out += len(tail)
    if total_out > cap:
        raise PNGValidationError(
            "decompression_bomb",
            f"IDAT stream inflates beyond safe limit ({cap} bytes)",
        )
    if total_out < expected:
        raise PNGValidationError(
            "corrupt_png",
            f"Truncated IDAT payload: got {total_out} bytes, expected {expected}",
        )


def validate_and_decode_png(
    data: bytes,
    *,
    max_file_bytes: int = 20 * 1024 * 1024,
    max_width: int = 16384,
    max_height: int = 16384,
    max_pixels: int = 64_000_000,
) -> ValidatedPNG:
    """Validate magic bytes, chunk CRCs, bomb limits, and decode PNG pixels safely."""
    if not data:
        raise PNGValidationError("empty_input", "Input payload is empty")
    if len(data) > max_file_bytes:
        raise PNGValidationError(
            "file_too_large",
            f"Input file size {len(data)} exceeds max_file_bytes={max_file_bytes}",
        )
    if len(data) < 8 or data[:8] != PNG_SIGNATURE:
        raise PNGValidationError("invalid_magic", "Input does not start with valid PNG magic bytes")

    try:
        chunks = parse_png_chunks(data, verify_crc=True)
        ihdr = parse_ihdr(chunks[0].data)
    except PNGFormatError as exc:
        raise PNGValidationError("corrupt_png", str(exc)) from exc

    if ihdr.width > max_width or ihdr.height > max_height:
        raise PNGValidationError(
            "decompression_bomb",
            f"Dimensions {ihdr.width}x{ihdr.height} exceed max {max_width}x{max_height}",
        )
    total_pixels = ihdr.width * ihdr.height
    if total_pixels > max_pixels:
        raise PNGValidationError(
            "decompression_bomb",
            f"Pixel count {total_pixels} exceeds max_pixels={max_pixels}",
        )

    # Guard against zlib bombs before calling Pillow decode
    max_inflate = max_pixels * 8 + ihdr.height + 1024  # worst case 16-bit RGBA
    _bounded_idat_inflate_check(chunks, ihdr, max_inflate_bytes=max_inflate)

    # Decode pixels with Pillow decompression bomb guard active
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        img = Image.open(io.BytesIO(data), formats=("PNG",))
        img.load()
    except Image.DecompressionBombError as exc:
        raise PNGValidationError("decompression_bomb", f"Decompression bomb rejected: {exc}") from exc
    except Exception as exc:
        raise PNGValidationError("corrupt_png", f"Failed to decode PNG image: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    if img.size != (ihdr.width, ihdr.height):
        raise PNGValidationError(
            "corrupt_png",
            f"Decoded size {img.size} does not match IHDR {(ihdr.width, ihdr.height)}",
        )

    return ValidatedPNG(raw_bytes=data, ihdr=ihdr, chunks=chunks, image=img)
