"""Low-level PNG chunk parser, serializer, metadata filter, and IDAT merger."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Literal

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

CRITICAL_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND"})
TRANSPARENCY_CHUNKS = frozenset({b"tRNS"})
COLOR_CRITICAL_CHUNKS = frozenset({b"iCCP", b"gAMA", b"cHRM", b"sRGB", b"sBIT", b"cICP", b"mDCV", b"cLLI"})
METADATA_CHUNKS = frozenset({b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME", b"pHYs", b"sPLT", b"hIST", b"bKGD"})

KeepMetadataMode = Literal["none", "color", "all"] | bool


class PNGFormatError(ValueError):
    """Raised when PNG framing, chunk structure, or CRCs are malformed."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """Represents a single PNG chunk."""

    chunk_type: bytes
    data: bytes
    crc: int

    def to_bytes(self) -> bytes:
        length = struct.pack(">I", len(self.data))
        crc_val = zlib.crc32(self.chunk_type + self.data) & 0xFFFFFFFF
        return length + self.chunk_type + self.data + struct.pack(">I", crc_val)


@dataclass(frozen=True, slots=True)
class IHDRInfo:
    """Parsed fields from the PNG IHDR chunk."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    compression_method: int
    filter_method: int
    interlace_method: int

    @property
    def channels(self) -> int:
        return {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[self.color_type]

    @property
    def bits_per_pixel(self) -> int:
        return self.bit_depth * self.channels

    def to_bytes(self) -> bytes:
        return struct.pack(
            ">IIBBBBB",
            self.width,
            self.height,
            self.bit_depth,
            self.color_type,
            self.compression_method,
            self.filter_method,
            self.interlace_method,
        )


def make_chunk(chunk_type: bytes, data: bytes) -> Chunk:
    """Construct a Chunk and compute its CRC32."""
    if len(chunk_type) != 4:
        raise ValueError(f"Chunk type must be 4 bytes, got {chunk_type!r}")
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return Chunk(chunk_type=chunk_type, data=data, crc=crc)


def parse_ihdr(data: bytes) -> IHDRInfo:
    """Parse and validate the 13-byte IHDR chunk payload."""
    if len(data) != 13:
        raise PNGFormatError(f"Invalid IHDR length {len(data)}, expected 13")
    width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", data)
    if width == 0 or height == 0:
        raise PNGFormatError(f"Invalid PNG dimensions: {width}x{height}")
    valid_depths = {
        0: (1, 2, 4, 8, 16),
        2: (8, 16),
        3: (1, 2, 4, 8),
        4: (8, 16),
        6: (8, 16),
    }
    if color_type not in valid_depths:
        raise PNGFormatError(f"Invalid PNG color_type: {color_type}")
    if bit_depth not in valid_depths[color_type]:
        raise PNGFormatError(f"Invalid bit_depth {bit_depth} for color_type {color_type}")
    if comp != 0 or flt != 0 or interlace not in (0, 1):
        raise PNGFormatError(
            f"Unsupported PNG header flags: compression={comp}, filter={flt}, interlace={interlace}"
        )
    return IHDRInfo(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        compression_method=comp,
        filter_method=flt,
        interlace_method=interlace,
    )


def parse_png_chunks(data: bytes, verify_crc: bool = True) -> list[Chunk]:
    """Parse raw PNG bytes into a validated list of Chunks."""
    if len(data) < 8 or data[:8] != PNG_SIGNATURE:
        raise PNGFormatError("Missing PNG magic signature")

    chunks: list[Chunk] = []
    offset = 8
    total_len = len(data)
    saw_iend = False

    while offset < total_len:
        if offset + 12 > total_len:
            raise PNGFormatError("Truncated PNG chunk header")
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        chunk_type = data[offset + 4 : offset + 8]
        data_start = offset + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > total_len:
            raise PNGFormatError(f"Truncated chunk payload for {chunk_type!r}")
        if not all((65 <= b <= 90) or (97 <= b <= 122) for b in chunk_type):
            raise PNGFormatError(f"Invalid chunk type bytes: {chunk_type!r}")

        payload = data[data_start:data_end]
        (crc_stored,) = struct.unpack(">I", data[data_end:crc_end])
        if verify_crc:
            crc_calc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
            if crc_calc != crc_stored:
                raise PNGFormatError(
                    f"CRC mismatch in chunk {chunk_type.decode('ascii', 'replace')}: "
                    f"stored=0x{crc_stored:08x} calc=0x{crc_calc:08x}"
                )

        chunks.append(Chunk(chunk_type=chunk_type, data=payload, crc=crc_stored))
        offset = crc_end
        if chunk_type == b"IEND":
            saw_iend = True
            break

    if not chunks or chunks[0].chunk_type != b"IHDR":
        raise PNGFormatError("PNG must start with IHDR chunk")
    if not saw_iend:
        raise PNGFormatError("PNG missing IEND chunk")
    return chunks


def normalize_keep_metadata(
    keep_metadata: KeepMetadataMode = "none",
    keep_color_chunks: bool = False,
) -> Literal["none", "color", "all"]:
    """Normalize boolean or string metadata retention setting."""
    if isinstance(keep_metadata, bool):
        mode: Literal["none", "color", "all"] = "all" if keep_metadata else "none"
    else:
        mode = keep_metadata
    if keep_color_chunks and mode == "none":
        return "color"
    return mode


def filter_ancillary_chunks(
    chunks: list[Chunk],
    keep_metadata: KeepMetadataMode = "none",
    keep_color_chunks: bool = False,
) -> list[Chunk]:
    """Return preserved ancillary chunks (excluding IHDR/PLTE/IDAT/IEND/tRNS) according to policy."""
    mode = normalize_keep_metadata(keep_metadata, keep_color_chunks)
    if mode == "none":
        return []
    preserved: list[Chunk] = []
    for chunk in chunks:
        ct = chunk.chunk_type
        if ct in CRITICAL_CHUNKS or ct in TRANSPARENCY_CHUNKS:
            continue
        if mode == "color":
            if ct in COLOR_CRITICAL_CHUNKS:
                preserved.append(chunk)
        elif mode == "all":
            preserved.append(chunk)
    return preserved


def merge_idat_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Combine consecutive or scattered IDAT chunks into a single IDAT chunk placed at first IDAT."""
    idat_payloads = [c.data for c in chunks if c.chunk_type == b"IDAT"]
    if not idat_payloads:
        raise PNGFormatError("PNG contains no IDAT chunks")
    merged = b"".join(idat_payloads)
    result: list[Chunk] = []
    inserted = False
    for chunk in chunks:
        if chunk.chunk_type == b"IDAT":
            if not inserted:
                result.append(make_chunk(b"IDAT", merged))
                inserted = True
        else:
            result.append(chunk)
    return result


def assemble_png(
    ihdr: IHDRInfo,
    idat_compressed: bytes,
    plte_data: bytes | None = None,
    trns_data: bytes | None = None,
    ancillary_chunks: list[Chunk] | None = None,
) -> bytes:
    """Assemble a canonical PNG byte stream with ordered chunks and single merged IDAT."""
    parts = [PNG_SIGNATURE, make_chunk(b"IHDR", ihdr.to_bytes()).to_bytes()]

    # Color-critical ancillary chunks (before PLTE per PNG spec)
    pre_plte_types = {b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP", b"mDCV", b"cLLI"}
    post_plte_types = {b"pHYs", b"sPLT", b"tIME", b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"hIST", b"bKGD"}

    extra = ancillary_chunks or []
    for chunk in extra:
        if chunk.chunk_type in pre_plte_types:
            parts.append(chunk.to_bytes())

    if plte_data is not None:
        parts.append(make_chunk(b"PLTE", plte_data).to_bytes())
    if trns_data is not None:
        parts.append(make_chunk(b"tRNS", trns_data).to_bytes())

    for chunk in extra:
        if chunk.chunk_type not in pre_plte_types and chunk.chunk_type not in CRITICAL_CHUNKS and chunk.chunk_type not in TRANSPARENCY_CHUNKS:
            if chunk.chunk_type in post_plte_types or chunk.chunk_type[0:1].islower():
                parts.append(chunk.to_bytes())

    parts.append(make_chunk(b"IDAT", idat_compressed).to_bytes())
    parts.append(make_chunk(b"IEND", b"").to_bytes())
    return b"".join(parts)
