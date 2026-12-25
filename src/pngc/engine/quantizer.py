"""Stage 5: Perceptual lossy palette quantization (median cut + K-means + Floyd-Steinberg)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pngc.engine.color_reduce import ReducedImage, pack_subbyte_indices, zero_transparent_rgb
from pngc.engine.metrics import compute_ssim


@dataclass(frozen=True, slots=True)
class QuantizationResult:
    """Result of lossy palette quantization."""

    reduced: ReducedImage
    reconstructed_rgba: np.ndarray
    palette_colors: int
    dithering: float
    ssim: float


def _rgba_to_perceptual(rgba: np.ndarray, premultiplied_alpha: bool = True) -> np.ndarray:
    """Map uint8 RGBA (N, 4) to weighted perceptual float32 coordinates for clustering."""
    f = rgba.astype(np.float32) / 255.0
    r, g, b, a = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    # Rec.709 YCbCr-inspired perceptual weights (luminance emphasized, blue de-emphasized)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564
    cr = (r - y) * 0.713
    if premultiplied_alpha:
        scale = np.maximum(a, 0.02)
        y = y * scale
        cb = cb * scale
        cr = cr * scale
    # Alpha weighted strongly so transparent vs opaque clusters separate cleanly
    return np.column_stack((y * 1.4, cb * 1.1, cr * 1.1, a * 1.8)).astype(np.float32)


def _median_cut_centers(
    rgba_pts: np.ndarray,
    weights: np.ndarray,
    max_colors: int,
    premultiplied_alpha: bool,
) -> np.ndarray:
    """Weighted median cut in perceptual color space returning up to max_colors RGBA centers."""
    perc = _rgba_to_perceptual(rgba_pts, premultiplied_alpha=premultiplied_alpha)
    n = len(rgba_pts)
    if n <= max_colors:
        return rgba_pts.astype(np.float32)

    # Each box is stored as index array into rgba_pts / perc / weights
    boxes: list[np.ndarray] = [np.arange(n, dtype=np.int32)]

    def _box_priority(idxs: np.ndarray) -> float:
        if len(idxs) <= 1:
            return 0.0
        pts = perc[idxs]
        w = weights[idxs]
        w_sum = float(np.sum(w))
        mean = np.sum(pts * w[:, None], axis=0) / max(w_sum, 1.0)
        var = np.sum(((pts - mean) ** 2) * w[:, None], axis=0)
        return float(np.sum(var))

    import heapq

    # Max-heap via negative priority
    heap: list[tuple[float, int, np.ndarray]] = []
    counter = 0
    heapq.heappush(heap, (-_box_priority(boxes[0]), counter, boxes[0]))

    while len(heap) < max_colors:
        neg_prio, _, idxs = heapq.heappop(heap)
        if neg_prio >= 0.0 or len(idxs) <= 1:
            heapq.heappush(heap, (neg_prio, counter, idxs))
            break

        pts = perc[idxs]
        w = weights[idxs]
        w_sum = float(np.sum(w))
        mean = np.sum(pts * w[:, None], axis=0) / max(w_sum, 1.0)
        axis_var = np.sum(((pts - mean) ** 2) * w[:, None], axis=0)
        axis = int(np.argmax(axis_var))

        order = np.argsort(pts[:, axis], kind="mergesort")
        sorted_idxs = idxs[order]
        sorted_w = w[order]
        cum_w = np.cumsum(sorted_w)
        half = cum_w[-1] * 0.5
        split = int(np.searchsorted(cum_w, half, side="left"))
        split = max(1, min(len(sorted_idxs) - 1, split))

        left = sorted_idxs[:split]
        right = sorted_idxs[split:]
        counter += 1
        heapq.heappush(heap, (-_box_priority(left), counter, left))
        counter += 1
        heapq.heappush(heap, (-_box_priority(right), counter, right))

    centers = np.empty((len(heap), 4), dtype=np.float32)
    for i, (_, _, idxs) in enumerate(heap):
        w = weights[idxs].astype(np.float32)
        if premultiplied_alpha:
            # Weight RGB by alpha so nearly-transparent pixels don't pollute opaque colors
            alpha_f = (rgba_pts[idxs, 3].astype(np.float32) / 255.0) * w
            a_sum = float(np.sum(alpha_f))
            w_sum = float(np.sum(w))
            if a_sum > 1e-6:
                centers[i, :3] = np.sum(rgba_pts[idxs, :3] * alpha_f[:, None], axis=0) / a_sum
            else:
                centers[i, :3] = 0.0
            centers[i, 3] = float(np.sum(rgba_pts[idxs, 3] * w) / max(w_sum, 1.0))
        else:
            w_sum = float(np.sum(w))
            centers[i] = np.sum(rgba_pts[idxs] * w[:, None], axis=0) / max(w_sum, 1.0)
    return centers


def _refine_palette_kmeans(
    rgba_pts: np.ndarray,
    weights: np.ndarray,
    init_centers_rgba: np.ndarray,
    premultiplied_alpha: bool,
    iterations: int = 5,
) -> np.ndarray:
    """Refine palette centroids with weighted K-means in perceptual space."""
    centers_rgba = init_centers_rgba.copy()
    pts_perc = _rgba_to_perceptual(rgba_pts, premultiplied_alpha=premultiplied_alpha)
    w_f = weights.astype(np.float32)
    k = len(centers_rgba)

    for _ in range(iterations):
        centers_perc = _rgba_to_perceptual(
            np.clip(np.rint(centers_rgba), 0, 255).astype(np.uint8),
            premultiplied_alpha=premultiplied_alpha,
        )
        tree = cKDTree(centers_perc)
        _, labels = tree.query(pts_perc, workers=1)

        new_centers = np.zeros_like(centers_rgba)
        counts = np.bincount(labels, weights=w_f, minlength=k)
        if premultiplied_alpha:
            alpha_w = w_f * (rgba_pts[:, 3].astype(np.float32) / 255.0)
            alpha_counts = np.bincount(labels, weights=alpha_w, minlength=k)
            for c in range(3):
                sums = np.bincount(labels, weights=rgba_pts[:, c].astype(np.float32) * alpha_w, minlength=k)
                new_centers[:, c] = np.where(alpha_counts > 1e-6, sums / np.maximum(alpha_counts, 1e-6), 0.0)
            a_sums = np.bincount(labels, weights=rgba_pts[:, 3].astype(np.float32) * w_f, minlength=k)
            new_centers[:, 3] = np.where(counts > 0, a_sums / np.maximum(counts, 1.0), centers_rgba[:, 3])
        else:
            for c in range(4):
                sums = np.bincount(labels, weights=rgba_pts[:, c].astype(np.float32) * w_f, minlength=k)
                new_centers[:, c] = np.where(counts > 0, sums / np.maximum(counts, 1.0), centers_rgba[:, c])

        empty = counts == 0
        if np.any(empty):
            new_centers[empty] = centers_rgba[empty]
        centers_rgba = new_centers

    palette_u8 = np.clip(np.rint(centers_rgba), 0, 255).astype(np.uint8)
    # Deduplicate identical RGBA palette entries
    uniq = np.unique(palette_u8.view(np.uint32).reshape(-1)).view(np.uint8).reshape(-1, 4)
    return uniq


def _map_pixels_nearest(rgba_u8: np.ndarray, palette_u8: np.ndarray) -> np.ndarray:
    """Map (H, W, 4) pixels to nearest palette indices using perceptual cKDTree."""
    h, w, _ = rgba_u8.shape
    flat = rgba_u8.reshape(-1, 4)
    # Deduplicate unique image colors first so cKDTree runs once per unique color, not per pixel!
    flat_u32 = np.ascontiguousarray(flat).view(np.uint32).reshape(-1)
    uniq_u32, inverse = np.unique(flat_u32, return_inverse=True)
    uniq_rgba = uniq_u32.view(np.uint8).reshape(-1, 4)

    pts_perc = _rgba_to_perceptual(uniq_rgba, premultiplied_alpha=True)
    pal_perc = _rgba_to_perceptual(palette_u8, premultiplied_alpha=True)
    _, pal_idx = cKDTree(pal_perc).query(pts_perc, workers=1)

    trans_pal = np.where(palette_u8[:, 3] == 0)[0]
    if len(trans_pal) > 0:
        pal_idx = np.where(uniq_rgba[:, 3] == 0, int(trans_pal[0]), pal_idx)

    return pal_idx[inverse].astype(np.uint8).reshape(h, w)


def _map_pixels_floyd_steinberg(
    rgba_u8: np.ndarray,
    palette_u8: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Apply Floyd-Steinberg error diffusion dithering with adjustable strength in [0, 1]."""
    if strength <= 0.0:
        return _map_pixels_nearest(rgba_u8, palette_u8)

    h, w, _ = rgba_u8.shape
    buf = rgba_u8.astype(np.float32).tolist()
    alpha_mask = (rgba_u8[:, :, 3] == 0).tolist()
    pal_f = palette_u8.astype(np.float32)
    sqrt_w = np.sqrt(np.array([2.0, 4.0, 1.0, 5.0], dtype=np.float32))
    pal_weighted = pal_f * sqrt_w
    pal_sq = np.sum(pal_weighted * pal_weighted, axis=1)
    pal_list = pal_f.tolist()
    pal_w_list = pal_weighted.tolist()
    pal_sq_list = pal_sq.tolist()
    sw0, sw1, sw2, sw3 = float(sqrt_w[0]), float(sqrt_w[1]), float(sqrt_w[2]), float(sqrt_w[3])
    n_pal = len(pal_list)

    trans_pal = np.where(palette_u8[:, 3] == 0)[0]
    trans_idx = int(trans_pal[0]) if len(trans_pal) > 0 else None

    indices = np.empty((h, w), dtype=np.uint8)
    s = float(min(1.0, max(0.0, strength)))
    cache: dict[tuple[int, int, int, int], int] = {}

    for y in range(h):
        row = buf[y]
        am_row = alpha_mask[y]
        xs = range(w) if (y % 2 == 0) else range(w - 1, -1, -1)
        dx_dir = 1 if (y % 2 == 0) else -1
        has_next = y + 1 < h
        next_row = buf[y + 1] if has_next else None
        am_next = alpha_mask[y + 1] if has_next else None

        for x in xs:
            if am_row[x] and trans_idx is not None:
                indices[y, x] = trans_idx
                continue

            px = row[x]
            r = 0.0 if px[0] < 0.0 else (255.0 if px[0] > 255.0 else px[0])
            g = 0.0 if px[1] < 0.0 else (255.0 if px[1] > 255.0 else px[1])
            b = 0.0 if px[2] < 0.0 else (255.0 if px[2] > 255.0 else px[2])
            a = 0.0 if px[3] < 0.0 else (255.0 if px[3] > 255.0 else px[3])

            key = (int(r) >> 1, int(g) >> 1, int(b) >> 1, int(a) >> 1)
            best = cache.get(key, -1)
            if best < 0:
                rw, gw, bw, aw = r * sw0, g * sw1, b * sw2, a * sw3
                best_d = 1e30
                for idx in range(n_pal):
                    pw = pal_w_list[idx]
                    d = pal_sq_list[idx] - 2.0 * (pw[0] * rw + pw[1] * gw + pw[2] * bw + pw[3] * aw)
                    if d < best_d:
                        best_d = d
                        best = idx
                cache[key] = best

            indices[y, x] = best
            if am_row[x]:
                continue

            p_best = pal_list[best]
            er = max(-48.0, min(48.0, (r - p_best[0]) * s))
            eg = max(-48.0, min(48.0, (g - p_best[1]) * s))
            eb = max(-48.0, min(48.0, (b - p_best[2]) * s))
            ea = max(-48.0, min(48.0, (a - p_best[3]) * s))

            nx = x + dx_dir
            if 0 <= nx < w and not am_row[nx]:
                t = row[nx]
                t[0] += er * 0.4375
                t[1] += eg * 0.4375
                t[2] += eb * 0.4375
                t[3] += ea * 0.4375
            if has_next and next_row is not None and am_next is not None:
                bx1 = x - dx_dir
                if 0 <= bx1 < w and not am_next[bx1]:
                    t = next_row[bx1]
                    t[0] += er * 0.1875
                    t[1] += eg * 0.1875
                    t[2] += eb * 0.1875
                    t[3] += ea * 0.1875
                if not am_next[x]:
                    t = next_row[x]
                    t[0] += er * 0.3125
                    t[1] += eg * 0.3125
                    t[2] += eb * 0.3125
                    t[3] += ea * 0.3125
                bx2 = x + dx_dir
                if 0 <= bx2 < w and not am_next[bx2]:
                    t = next_row[bx2]
                    t[0] += er * 0.0625
                    t[1] += eg * 0.0625
                    t[2] += eb * 0.0625
                    t[3] += ea * 0.0625

    return indices


def build_palette_from_image(
    rgba_u8: np.ndarray,
    max_colors: int = 256,
    premultiplied_alpha: bool = True,
) -> np.ndarray:
    """Generate a perceptual RGBA palette of <= max_colors entries."""
    rgba_clean = zero_transparent_rgb(rgba_u8)
    flat_u32 = np.ascontiguousarray(rgba_clean).view(np.uint32).reshape(-1)
    uniq_u32, counts = np.unique(flat_u32, return_counts=True)
    uniq_rgba = uniq_u32.view(np.uint8).reshape(-1, 4)

    if len(uniq_rgba) <= max_colors:
        palette = uniq_rgba
    else:
        # Subsample only if unique colors are extremely numerous (>65536) to keep clustering fast
        if len(uniq_rgba) > 65536:
            order = np.argsort(counts)[::-1]
            # Keep top 32768 most frequent + uniform sample of 32768 remaining
            top = order[:32768]
            rest = order[32768:]
            step = max(1, len(rest) // 32768)
            sel = np.concatenate([top, rest[::step]])
            sample_rgba = uniq_rgba[sel]
            sample_weights = counts[sel]
        else:
            sample_rgba = uniq_rgba
            sample_weights = counts

        has_transparent = bool(np.any(rgba_clean[:, :, 3] == 0))
        target_k = max(1, max_colors - (1 if has_transparent else 0))
        opaque_or_semi = sample_rgba[sample_rgba[:, 3] > 0]
        opaque_weights = sample_weights[sample_rgba[:, 3] > 0]
        if len(opaque_or_semi) == 0:
            return np.array([[0, 0, 0, 0]], dtype=np.uint8)

        init = _median_cut_centers(
            opaque_or_semi,
            opaque_weights,
            target_k,
            premultiplied_alpha=premultiplied_alpha,
        )
        palette = _refine_palette_kmeans(
            opaque_or_semi,
            opaque_weights,
            init,
            premultiplied_alpha=premultiplied_alpha,
            iterations=5,
        )
        if has_transparent:
            palette = np.vstack([np.array([[0, 0, 0, 0]], dtype=np.uint8), palette])

    # Sort palette so alpha < 255 entries come first -> compact tRNS
    order = np.lexsort((palette[:, 2], palette[:, 1], palette[:, 0], palette[:, 3]))
    return np.ascontiguousarray(palette[order], dtype=np.uint8)


def quantize_single(
    rgba_u8: np.ndarray,
    *,
    max_colors: int = 256,
    dithering: float = 0.5,
    premultiplied_alpha: bool = True,
    ref_for_ssim: np.ndarray | None = None,
) -> QuantizationResult:
    """Quantize RGBA image to <= max_colors with specified Floyd-Steinberg dithering strength."""
    rgba_clean = zero_transparent_rgb(rgba_u8)
    palette = build_palette_from_image(
        rgba_clean,
        max_colors=max_colors,
        premultiplied_alpha=premultiplied_alpha,
    )
    indices = _map_pixels_floyd_steinberg(rgba_clean, palette, strength=dithering)
    reconstructed = palette[indices]
    ref = ref_for_ssim if ref_for_ssim is not None else rgba_u8
    ssim = compute_ssim(ref, reconstructed)

    n_colors = len(palette)
    if n_colors <= 2:
        bit_depth = 1
    elif n_colors <= 4:
        bit_depth = 2
    elif n_colors <= 16:
        bit_depth = 4
    else:
        bit_depth = 8

    plte_data = palette[:, :3].tobytes()
    alphas = palette[:, 3]
    non_opaque = np.where(alphas < 255)[0]
    trns_data = alphas[: int(non_opaque[-1]) + 1].tobytes() if len(non_opaque) > 0 else None

    h, w, _ = rgba_u8.shape
    reduced = ReducedImage(
        width=w,
        height=h,
        bit_depth=bit_depth,
        color_type=3,
        packed_rows=pack_subbyte_indices(indices, bit_depth),
        plte_data=plte_data,
        trns_data=trns_data,
    )
    return QuantizationResult(
        reduced=reduced,
        reconstructed_rgba=reconstructed,
        palette_colors=n_colors,
        dithering=dithering,
        ssim=ssim,
    )


def quantize_to_target(
    ref_rgba: np.ndarray,
    *,
    quality_target: float = 0.95,
    max_colors: int = 256,
    dithering: float | None = None,
    premultiplied_alpha: bool = True,
) -> QuantizationResult | None:
    """Search palette sizes and dithering to meet quality_target with minimal palette/entropy.

    Returns None if even max_colors cannot meet quality_target (caller falls back to lossless).
    """
    rgba_u8 = (ref_rgba >> 8).astype(np.uint8) if ref_rgba.dtype == np.uint16 else ref_rgba
    max_c = max(2, min(256, max_colors))

    # Candidate color budgets in ascending order of bit-depth/entropy footprint
    budgets = [c for c in (16, 32, 64, 128, 192, 256) if c < max_c] + [max_c]
    dither_levels = [dithering] if dithering is not None else [0.0, 0.5]

    best_meeting: QuantizationResult | None = None

    # Pass 1: try dither=0.0 first (vectorized C cKDTree + smallest DEFLATE entropy)
    if dithering is None:
        for k in budgets:
            res = quantize_single(
                rgba_u8,
                max_colors=k,
                dithering=0.0,
                premultiplied_alpha=premultiplied_alpha,
                ref_for_ssim=ref_rgba,
            )
            if res.ssim >= quality_target:
                return res
        # Pass 2: if zero-dither didn't hit target, try Floyd-Steinberg dithering at higher budgets
        for k in budgets[-2:]:
            res = quantize_single(
                rgba_u8,
                max_colors=k,
                dithering=0.5,
                premultiplied_alpha=premultiplied_alpha,
                ref_for_ssim=ref_rgba,
            )
            if res.ssim >= quality_target:
                return res
        return None

    for k in budgets:
        res = quantize_single(
            rgba_u8,
            max_colors=k,
            dithering=dithering,
            premultiplied_alpha=premultiplied_alpha,
            ref_for_ssim=ref_rgba,
        )
        if res.ssim >= quality_target:
            return res

    return best_meeting
