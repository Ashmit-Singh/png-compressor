"""Stage 3 & 4: Alpha RGB zeroing and lossless PNG color-type / bit-depth reduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pngc.engine.png_chunks import IHDRInfo


@dataclass(slots=True)
class ReducedImage:
    """Losslessly reduced image ready for scanline filtering and DEFLATE encoding."""

    width: int
    height: int
    bit_depth: int
    color_type: int
    packed_rows: np.ndarray  # shape (height, row_bytes), dtype=uint8
    plte_data: bytes | None = None
    trns_data: bytes | None = None

    def ihdr(self, interlace_method: int = 0) -> IHDRInfo:
        return IHDRInfo(
            width=self.width,
            height=self.height,
            bit_depth=self.bit_depth,
            color_type=self.color_type,
            compression_method=0,
            filter_method=0,
            interlace_method=interlace_method,
        )


def zero_transparent_rgb(rgba: np.ndarray) -> np.ndarray:
    """Zero out R, G, B channels where alpha == 0 (visually lossless, improves compression)."""
    out = rgba.copy()
    alpha = out[:, :, 3]
    mask = alpha == 0
    if np.any(mask):
        out[mask, 0] = 0
        out[mask, 1] = 0
        out[mask, 2] = 0
    return out


def pack_subbyte_indices(indices: np.ndarray, bit_depth: int) -> np.ndarray:
    """Pack 2D uint8 sample array (H, W) with values in [0, 2^bit_depth) into PNG scanline bytes."""
    if bit_depth == 8:
        return np.ascontiguousarray(indices, dtype=np.uint8)
    h, w = indices.shape
    samples_per_byte = 8 // bit_depth
    pad = (-w) % samples_per_byte
    if pad:
        padded = np.pad(indices, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    else:
        padded = indices
    grouped = padded.reshape(h, -1, samples_per_byte).astype(np.uint8)
    packed = np.zeros((h, grouped.shape[1]), dtype=np.uint8)
    for idx in range(samples_per_byte):
        shift = (samples_per_byte - 1 - idx) * bit_depth
        packed |= grouped[:, :, idx] << shift
    return np.ascontiguousarray(packed, dtype=np.uint8)


def _min_subbyte_depth_for_count(n_colors: int) -> int:
    if n_colors <= 2:
        return 1
    if n_colors <= 4:
        return 2
    if n_colors <= 16:
        return 4
    return 8


def _try_lossless_gray_bit_depth(gray: np.ndarray) -> tuple[int, np.ndarray] | None:
    """Return (bit_depth, scaled_samples) if 8-bit grayscale fits losslessly in 1, 2, or 4 bits."""
    # 1-bit: values must all be 0 or 255
    if np.all((gray == 0) | (gray == 255)):
        return 1, (gray >> 7).astype(np.uint8)
    # 2-bit: values must be multiples of 85 (0, 85, 170, 255)
    if np.all((gray % 85) == 0):
        return 2, (gray // 85).astype(np.uint8)
    # 4-bit: values must be multiples of 17 (0, 17, ..., 255)
    if np.all((gray % 17) == 0):
        return 4, (gray // 17).astype(np.uint8)
    return None


def _pack_16bit_channels(arr: np.ndarray) -> np.ndarray:
    """Pack (H, W, C) uint16 array into big-endian byte rows (H, W*C*2) uint8."""
    h, w = arr.shape[:2]
    be = arr.astype(">u2", copy=False)
    return np.ascontiguousarray(be.view(np.uint8).reshape(h, -1))


def _build_indexed_candidate(rgba_u8: np.ndarray) -> ReducedImage | None:
    """Attempt lossless indexed-palette reduction if <= 256 unique RGBA colors exist."""
    h, w, _ = rgba_u8.shape
    flat_u32 = np.ascontiguousarray(rgba_u8).view(np.uint32).reshape(-1)
    unique_u32, inverse = np.unique(flat_u32, return_inverse=True)
    n_colors = len(unique_u32)
    if n_colors > 256:
        return None

    unique_rgba = unique_u32.view(np.uint8).reshape(n_colors, 4)
    # Sort so entries with alpha < 255 come first -> minimal tRNS chunk length,
    # and sort within groups by luminance/RGB for better LZ/filter locality.
    order = np.lexsort((unique_rgba[:, 2], unique_rgba[:, 1], unique_rgba[:, 0], unique_rgba[:, 3]))
    sorted_rgba = unique_rgba[order]

    # Map old unique index -> new sorted index
    inv_remap = np.empty(n_colors, dtype=np.uint8)
    inv_remap[order] = np.arange(n_colors, dtype=np.uint8)
    indices = inv_remap[inverse].reshape(h, w)

    plte_data = sorted_rgba[:, :3].tobytes()
    alphas = sorted_rgba[:, 3]
    non_opaque = np.where(alphas < 255)[0]
    if len(non_opaque) > 0:
        last_trns = int(non_opaque[-1]) + 1
        trns_data = alphas[:last_trns].tobytes()
    else:
        trns_data = None

    bit_depth = _min_subbyte_depth_for_count(n_colors)
    packed = pack_subbyte_indices(indices, bit_depth)
    return ReducedImage(
        width=w,
        height=h,
        bit_depth=bit_depth,
        color_type=3,
        packed_rows=packed,
        plte_data=plte_data,
        trns_data=trns_data,
    )


def reduce_color_and_depth(
    rgba: np.ndarray,
    *,
    zero_alpha_rgb: bool = True,
) -> list[ReducedImage]:
    """Produce ordered candidate lossless ReducedImage encodings (most compact first)."""
    if zero_alpha_rgb:
        rgba = zero_transparent_rgb(rgba)

    h, w, c = rgba.shape
    assert c == 4

    # Handle 16-bit images
    if rgba.dtype == np.uint16:
        # Check if lossless 16->8 reduction applies (every sample satisfies hi == lo)
        if np.all((rgba >> 8) == (rgba & 0xFF)):
            rgba_u8 = (rgba >> 8).astype(np.uint8)
            return reduce_color_and_depth(rgba_u8, zero_alpha_rgb=False)

        is_opaque = bool(np.all(rgba[:, :, 3] == 65535))
        is_gray = bool(
            np.array_equal(rgba[:, :, 0], rgba[:, :, 1])
            and np.array_equal(rgba[:, :, 0], rgba[:, :, 2])
        )
        if is_gray and is_opaque:
            return [ReducedImage(w, h, 16, 0, _pack_16bit_channels(rgba[:, :, 0:1]))]
        if is_gray:
            ga = rgba[:, :, (0, 3)]
            return [ReducedImage(w, h, 16, 4, _pack_16bit_channels(ga))]
        if is_opaque:
            return [ReducedImage(w, h, 16, 2, _pack_16bit_channels(rgba[:, :, :3]))]
        return [ReducedImage(w, h, 16, 6, _pack_16bit_channels(rgba))]

    rgba_u8 = np.ascontiguousarray(rgba, dtype=np.uint8)
    is_opaque = bool(np.all(rgba_u8[:, :, 3] == 255))
    is_gray = bool(
        np.array_equal(rgba_u8[:, :, 0], rgba_u8[:, :, 1])
        and np.array_equal(rgba_u8[:, :, 0], rgba_u8[:, :, 2])
    )

    candidates: list[ReducedImage] = []

    # 1. Grayscale direct reduction (no PLTE overhead)
    if is_gray and is_opaque:
        gray = rgba_u8[:, :, 0]
        sub = _try_lossless_gray_bit_depth(gray)
        if sub is not None:
            bd, samples = sub
            candidates.append(ReducedImage(w, h, bd, 0, pack_subbyte_indices(samples, bd)))
        else:
            candidates.append(ReducedImage(w, h, 8, 0, np.ascontiguousarray(gray)))

    # 2. Indexed palette reduction (if <= 256 unique RGBA colors)
    indexed = _build_indexed_candidate(rgba_u8)
    if indexed is not None:
        # If gray+opaque fit in 1/2/4 bit directly, gray has 0 PLTE overhead and <= bit depth.
        # If gray+opaque was 8-bit (arbitrary levels <=16 colors), indexed 1/2/4-bit can beat gray 8-bit.
        if is_gray and is_opaque and candidates:
            gray_cand = candidates[0]
            if indexed.bit_depth < gray_cand.bit_depth:
                # Compare rough uncompressed footprint including PLTE chunk overhead
                gray_est = h * gray_cand.packed_rows.shape[1]
                idx_est = h * indexed.packed_rows.shape[1] + len(indexed.plte_data or b"") + 12
                if idx_est < gray_est:
                    candidates.insert(0, indexed)
                else:
                    candidates.append(indexed)
        else:
            candidates.append(indexed)

    # 3. Truecolor / GrayA fallback candidate (also kept as backup for tiny images where PLTE > savings)
    if is_gray and is_opaque:
        if not candidates:
            candidates.append(ReducedImage(w, h, 8, 0, np.ascontiguousarray(rgba_u8[:, :, 0])))
    elif is_gray:
        ga = np.ascontiguousarray(rgba_u8[:, :, (0, 3)]).reshape(h, w * 2)
        candidates.append(ReducedImage(w, h, 8, 4, ga))
    elif is_opaque:
        rgb = np.ascontiguousarray(rgba_u8[:, :, :3]).reshape(h, w * 3)
        candidates.append(ReducedImage(w, h, 8, 2, rgb))
    else:
        candidates.append(ReducedImage(w, h, 8, 6, np.ascontiguousarray(rgba_u8).reshape(h, w * 4)))

    # Sort candidates by estimated raw byte size (image data + PLTE + tRNS overhead)
    def _estimate_bytes(cand: ReducedImage) -> int:
        plte_len = (len(cand.plte_data) + 12) if cand.plte_data else 0
        trns_len = (len(cand.trns_data) + 12) if cand.trns_data else 0
        return cand.packed_rows.size + cand.height + plte_len + trns_len

    candidates.sort(key=_estimate_bytes)
    return candidates
