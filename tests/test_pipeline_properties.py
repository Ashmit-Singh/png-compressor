"""End-to-end pipeline, property, corpus, and decoder fuzz tests."""

from __future__ import annotations

import io
import random

import numpy as np
import pytest
from PIL import Image

from pngc.engine.interlacing import decode_png_to_rgba_array
from pngc.engine.metrics import evaluate_quality
from pngc.engine.pipeline import PRESETS, CompressionOptions, compress_png
from pngc.engine.png_chunks import parse_ihdr, parse_png_chunks
from pngc.engine.validator import PNGValidationError, validate_and_decode_png
from tests.corpus_gen import gen_corpus, gen_corrupted_cases


@pytest.mark.parametrize("preset", ["fast", "balanced", "max"])
def test_lossless_presets_on_full_corpus(preset: str) -> None:
    corpus = gen_corpus()
    for name, raw in corpus.items():
        res = compress_png(raw, CompressionOptions(preset=preset))  # type: ignore[arg-type]
        assert res.compressed_size <= res.original_size, f"{name} grew under {preset}"
        assert res.bit_exact is True, f"{name} lost bit-exactness under {preset}"
        assert res.quality_score == 1.0

        # Independently verify decoded output against original
        v_in = validate_and_decode_png(raw)
        v_out = validate_and_decode_png(res.output_bytes)
        arr_in, _ = decode_png_to_rgba_array(raw, v_in.chunks, v_in.ihdr, v_in.image)
        arr_out, _ = decode_png_to_rgba_array(res.output_bytes, v_out.chunks, v_out.ihdr, v_out.image)
        q = evaluate_quality(arr_in, arr_out, ignore_transparent_rgb=True)
        assert q.bit_exact is True, f"Independent check failed on {name}"


@pytest.mark.parametrize(
    "preset,target",
    [("lossy-high", 0.98), ("lossy-balanced", 0.95), ("lossy-aggressive", 0.90)],
)
def test_lossy_presets_respect_quality_floor(preset: str, target: float) -> None:
    corpus = gen_corpus()
    for name, raw in corpus.items():
        res = compress_png(raw, CompressionOptions(preset=preset))  # type: ignore[arg-type]
        assert res.compressed_size <= res.original_size, f"{name} grew under {preset}"
        assert res.quality_score >= target, f"{name} SSIM {res.quality_score} < {target}"


def test_keep_metadata_and_color_chunks_and_interlace() -> None:
    # Build PNG with gAMA + tEXt
    raw = gen_corrupted_cases()["valid_with_gama"]
    res_strip = compress_png(raw, CompressionOptions(preset="fast", keep_metadata="none"))
    res_color = compress_png(raw, CompressionOptions(preset="fast", keep_metadata="color"))
    types_strip = {c.chunk_type for c in parse_png_chunks(res_strip.output_bytes)}
    types_color = {c.chunk_type for c in parse_png_chunks(res_color.output_bytes)}
    assert b"gAMA" not in types_strip
    assert b"gAMA" in types_color

    # Adam7 preservation when explicitly requested
    interlaced = gen_corpus()["interlaced"]
    res_keep_i = compress_png(interlaced, CompressionOptions(preset="fast", keep_interlaced=True))
    res_strip_i = compress_png(interlaced, CompressionOptions(preset="fast", keep_interlaced=False))
    assert parse_ihdr(parse_png_chunks(res_strip_i.output_bytes)[0].data).interlace_method == 0
    assert res_keep_i.bit_exact and res_strip_i.bit_exact


def test_property_random_images_lossless_roundtrip() -> None:
    """Property test: 20 randomized synthetic images compress losslessly with bit-exact decode."""
    rng = np.random.default_rng(2026)
    for i in range(20):
        w = int(rng.integers(1, 65))
        h = int(rng.integers(1, 65))
        mode = ["RGBA", "RGB", "L"][i % 3]
        if i % 4 == 0:
            # Low color count (indexed candidate)
            palette = rng.integers(0, 256, size=(int(rng.integers(2, 20)), 4), dtype=np.uint8)
            idx = rng.integers(0, len(palette), size=(h, w))
            arr = palette[idx]
            img = Image.fromarray(arr)
        else:
            shape = (h, w, 4) if mode == "RGBA" else ((h, w, 3) if mode == "RGB" else (h, w))
            arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
            img = Image.fromarray(arr)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        res = compress_png(raw, CompressionOptions(preset="balanced"))
        assert res.compressed_size <= res.original_size
        assert res.bit_exact is True


def test_fuzz_decoder_never_crashes_unhandled() -> None:
    """Fuzz test: mutated and random byte payloads must cleanly raise PNGValidationError."""
    rng = random.Random(1337)
    base = bytearray(gen_corpus()["icon"])
    for _ in range(100):
        mutated = bytearray(base)
        for _ in range(rng.randint(1, 8)):
            pos = rng.randint(0, len(mutated) - 1)
            mutated[pos] ^= rng.randint(1, 255)
        try:
            validate_and_decode_png(bytes(mutated), max_file_bytes=1024 * 1024)
        except PNGValidationError:
            pass

    for _ in range(50):
        noise = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 256)))
        with pytest.raises(PNGValidationError):
            validate_and_decode_png(noise)

    assert set(PRESETS) == {
        "fast",
        "balanced",
        "max",
        "forensic",
        "lossy-high",
        "lossy-balanced",
        "lossy-aggressive",
    }


def test_forensic_preset_preserves_metadata_hidden_rgb_and_audit_receipt() -> None:
    import hashlib
    import struct
    from pngc.engine.png_chunks import assemble_png, make_chunk, parse_png_chunks
    from pngc.engine.png_chunks import IHDRInfo
    import zlib

    # Create a 4x4 RGBA image with non-zero RGB under alpha=0 pixels
    arr = np.zeros((4, 4, 4), dtype=np.uint8)
    arr[0, 0] = [123, 45, 67, 0]  # fully transparent but distinct hidden RGB
    arr[1, 1] = [255, 0, 128, 255]
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(4))
    raw = assemble_png(
        IHDRInfo(4, 4, 8, 6, 0, 0, 0),
        zlib.compress(raw_rows),
        ancillary_chunks=[
            make_chunk(b"gAMA", struct.pack(">I", 45455)),
            make_chunk(b"tEXt", b"Author\x00forensic-lab"),
        ],
    )

    # Even if caller passes mode='lossy' and keep_metadata='none', forensic enforces lossless + all metadata + raw alpha RGB
    res = compress_png(
        raw,
        CompressionOptions(preset="forensic", mode="lossy", keep_metadata="none", zero_alpha_rgb=True),
    )
    assert res.mode == "lossless"
    assert res.bit_exact is True
    assert res.audit_receipt is not None
    receipt = res.audit_receipt.to_dict()
    assert receipt["schema_version"] == "1.1"
    assert receipt["deterministic"] is True
    assert receipt["ms_ssim"] == 1.0
    assert receipt["delta_e_mean"] == 0.0
    assert receipt["delta_e_p95"] == 0.0
    assert receipt["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["output_sha256"] == hashlib.sha256(res.output_bytes).hexdigest()
    assert receipt["input_pixel_sha256"] == receipt["output_pixel_sha256"]
    assert receipt["pixels_bit_exact"] is True
    assert "gAMA" in receipt["chunks_preserved"]
    assert "tEXt" in receipt["chunks_preserved"]
    assert receipt["chunks_stripped"] == []

    # Independently confirm hidden RGB under alpha=0 was preserved
    v_out = validate_and_decode_png(res.output_bytes)
    out_arr, _ = decode_png_to_rgba_array(res.output_bytes, v_out.chunks, v_out.ihdr, v_out.image)
    assert tuple(int(x) for x in out_arr[0, 0]) == (123, 45, 67, 0)
    out_types = {c.chunk_type for c in parse_png_chunks(res.output_bytes)}
    assert b"gAMA" in out_types and b"tEXt" in out_types
