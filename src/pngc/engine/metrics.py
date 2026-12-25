"""Perceptual image quality metrics (SSIM, DSSIM, PSNR) with alpha awareness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Quality comparison between reference and candidate images."""

    ssim: float
    dssim: float
    psnr: float
    bit_exact: bool
    ms_ssim: float = 1.0
    delta_e_mean: float = 0.0
    delta_e_p95: float = 0.0


def _to_float01(arr: np.ndarray) -> np.ndarray:
    """Normalize uint8 or uint16 RGBA array to float64 in [0.0, 1.0]."""
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 65535.0
    return arr.astype(np.float64) / 255.0


def _channel_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Wang et al. SSIM for a single 2D float64 channel in [0, 1]."""
    h, w = img1.shape
    if h < 2 or w < 2:
        diff = float(np.mean((img1 - img2) ** 2))
        return 1.0 if diff == 0.0 else max(0.0, 1.0 - diff)

    sigma = min(1.5, max(0.5, min(h, w) / 7.0))
    c1 = 0.01**2
    c2 = 0.03**2

    mu1 = gaussian_filter(img1, sigma=sigma, mode="reflect")
    mu2 = gaussian_filter(img2, sigma=sigma, mode="reflect")

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, gaussian_filter(img1 * img1, sigma=sigma, mode="reflect") - mu1_sq)
    sigma2_sq = np.maximum(0.0, gaussian_filter(img2 * img2, sigma=sigma, mode="reflect") - mu2_sq)
    sigma12 = gaussian_filter(img1 * img2, sigma=sigma, mode="reflect") - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def compute_ssim(ref_rgba: np.ndarray, test_rgba: np.ndarray) -> float:
    """Compute alpha-aware perceptual SSIM in [0.0, 1.0] over RGBA arrays."""
    if ref_rgba.shape != test_rgba.shape:
        raise ValueError(f"Shape mismatch: {ref_rgba.shape} vs {test_rgba.shape}")
    if ref_rgba.dtype == test_rgba.dtype and np.array_equal(ref_rgba, test_rgba):
        return 1.0

    r = _to_float01(ref_rgba)
    t = _to_float01(test_rgba)

    # Evaluate premultiplied R, G, B (so transparent noise doesn't skew RGB) + alpha channel
    ra = r[:, :, 3:4]
    ta = t[:, :, 3:4]
    r_premul = r[:, :, :3] * ra
    t_premul = t[:, :, :3] * ta

    has_alpha = bool(np.any(ra < 1.0) or np.any(ta < 1.0))
    scores = [
        _channel_ssim(r_premul[:, :, 0], t_premul[:, :, 0]),
        _channel_ssim(r_premul[:, :, 1], t_premul[:, :, 1]),
        _channel_ssim(r_premul[:, :, 2], t_premul[:, :, 2]),
    ]
    if has_alpha:
        scores.append(_channel_ssim(ra[:, :, 0], ta[:, :, 0]))

    # Rec.709 perceptual channel weights + alpha
    if has_alpha:
        weights = (0.2126 * 0.8, 0.7152 * 0.8, 0.0722 * 0.8, 0.2)
    else:
        weights = (0.2126, 0.7152, 0.0722)
    weighted = sum(s * w for s, w in zip(scores, weights))
    return float(np.clip(weighted, 0.0, 1.0))


def _channel_ms_ssim(img1: np.ndarray, img2: np.ndarray, max_scales: int = 5) -> float:
    """Compute Wang et al. Multi-Scale SSIM for a single 2D float64 channel in [0, 1]."""
    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float64)
    c1 = 0.01**2
    c2 = 0.03**2

    a = img1
    b = img2
    mcs_vals: list[float] = []
    ssim_last = 1.0
    scales_used = 0

    for _ in range(max_scales):
        h, w = a.shape
        if h < 2 or w < 2:
            break
        sigma = min(1.5, max(0.5, min(h, w) / 7.0))
        mu1 = gaussian_filter(a, sigma=sigma, mode="reflect")
        mu2 = gaussian_filter(b, sigma=sigma, mode="reflect")
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        s1_sq = np.maximum(0.0, gaussian_filter(a * a, sigma=sigma, mode="reflect") - mu1_sq)
        s2_sq = np.maximum(0.0, gaussian_filter(b * b, sigma=sigma, mode="reflect") - mu2_sq)
        s12 = gaussian_filter(a * b, sigma=sigma, mode="reflect") - mu1_mu2

        cs_map = (2.0 * s12 + c2) / np.maximum(s1_sq + s2_sq + c2, 1e-12)
        cs_val = float(np.clip(np.mean(cs_map), 1e-6, 1.0))
        l_map = (2.0 * mu1_mu2 + c1) / np.maximum(mu1_sq + mu2_sq + c1, 1e-12)
        ssim_last = float(np.clip(np.mean(l_map * cs_map), 1e-6, 1.0))
        mcs_vals.append(cs_val)
        scales_used += 1

        if min(h, w) < 16 or scales_used >= max_scales:
            break
        # 2x average downsample (crop odd trailing edge if needed)
        h2 = (h // 2) * 2
        w2 = (w // 2) * 2
        a = 0.25 * (a[:h2:2, :w2:2] + a[1:h2:2, :w2:2] + a[:h2:2, 1:w2:2] + a[1:h2:2, 1:w2:2])
        b = 0.25 * (b[:h2:2, :w2:2] + b[1:h2:2, :w2:2] + b[:h2:2, 1:w2:2] + b[1:h2:2, 1:w2:2])

    if scales_used == 0:
        return _channel_ssim(img1, img2)
    if scales_used == 1:
        return ssim_last

    w_slice = weights[:scales_used]
    w_slice = w_slice / np.sum(w_slice)
    prod = 1.0
    for i in range(scales_used - 1):
        prod *= mcs_vals[i] ** float(w_slice[i])
    prod *= ssim_last ** float(w_slice[-1])
    return float(np.clip(prod, 0.0, 1.0))


def compute_ms_ssim(ref_rgba: np.ndarray, test_rgba: np.ndarray) -> float:
    """Compute alpha-aware Multi-Scale SSIM (MS-SSIM) in [0.0, 1.0] over RGBA arrays."""
    if ref_rgba.shape != test_rgba.shape:
        raise ValueError(f"Shape mismatch: {ref_rgba.shape} vs {test_rgba.shape}")
    if ref_rgba.dtype == test_rgba.dtype and np.array_equal(ref_rgba, test_rgba):
        return 1.0

    r = _to_float01(ref_rgba)
    t = _to_float01(test_rgba)
    ra = r[:, :, 3:4]
    ta = t[:, :, 3:4]
    r_premul = r[:, :, :3] * ra
    t_premul = t[:, :, :3] * ta

    has_alpha = bool(np.any(ra < 1.0) or np.any(ta < 1.0))
    scores = [
        _channel_ms_ssim(r_premul[:, :, 0], t_premul[:, :, 0]),
        _channel_ms_ssim(r_premul[:, :, 1], t_premul[:, :, 1]),
        _channel_ms_ssim(r_premul[:, :, 2], t_premul[:, :, 2]),
    ]
    if has_alpha:
        scores.append(_channel_ms_ssim(ra[:, :, 0], ta[:, :, 0]))
        weights = (0.2126 * 0.8, 0.7152 * 0.8, 0.0722 * 0.8, 0.2)
    else:
        weights = (0.2126, 0.7152, 0.0722)
    return float(np.clip(sum(s * w for s, w in zip(scores, weights)), 0.0, 1.0))


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float array in [0, 1] (..., 3) to CIE L*a*b* (D65)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # sRGB D65 -> XYZ
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ m.T
    ref_white = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref_white
    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def compute_ciede2000_stats(ref_rgba: np.ndarray, test_rgba: np.ndarray) -> tuple[float, float]:
    """Return (mean_delta_e2000, p95_delta_e2000) on premultiplied sRGB pixels."""
    if ref_rgba.shape != test_rgba.shape:
        raise ValueError(f"Shape mismatch: {ref_rgba.shape} vs {test_rgba.shape}")
    if ref_rgba.dtype == test_rgba.dtype and np.array_equal(ref_rgba, test_rgba):
        return 0.0, 0.0

    r = _to_float01(ref_rgba)
    t = _to_float01(test_rgba)
    lab1 = _srgb_to_lab(r[:, :, :3] * r[:, :, 3:4])
    lab2 = _srgb_to_lab(t[:, :, :3] * t[:, :, 3:4])

    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.sqrt(a1 * a1 + b1 * b1)
    c2 = np.sqrt(a2 * a2 + b2 * b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1p = a1 * (1.0 + g)
    a2p = a2 * (1.0 + g)
    c1p = np.sqrt(a1p * a1p + b1 * b1)
    c2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2p - c1p

    prod_c = c1p * c2p
    dh = h2p - h1p
    dh_p = np.where(
        prod_c == 0.0,
        0.0,
        np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0)),
    )
    dH_p = 2.0 * np.sqrt(np.maximum(prod_c, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_abs = np.abs(h1p - h2p)
    h_bar_p = np.where(
        prod_c == 0.0,
        h_sum,
        np.where(h_abs <= 180.0, 0.5 * h_sum, np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))),
    )

    t_term = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    s_l = 1.0 + (0.015 * ((l_bar_p - 50.0) ** 2)) / np.sqrt(20.0 + ((l_bar_p - 50.0) ** 2))
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t_term
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    de = np.sqrt(
        np.maximum(
            0.0,
            (dl_p / s_l) ** 2
            + (dc_p / s_c) ** 2
            + (dH_p / s_h) ** 2
            + r_t * (dc_p / s_c) * (dH_p / s_h),
        )
    )
    return float(np.mean(de)), float(np.percentile(de, 95))


def evaluate_quality(
    ref_rgba: np.ndarray,
    test_rgba: np.ndarray,
    *,
    ignore_transparent_rgb: bool = True,
) -> QualityReport:
    """Compute full perceptual quality report and bit-exactness status."""
    if ignore_transparent_rgb:
        ref_a = ref_rgba[:, :, 3]
        test_a = test_rgba[:, :, 3]
        alpha_match = bool(np.array_equal(ref_a, test_a))
        if alpha_match:
            vis = ref_a > 0
            bit_exact = bool(np.array_equal(ref_rgba[vis], test_rgba[vis]))
        else:
            bit_exact = False
    else:
        bit_exact = bool(ref_rgba.dtype == test_rgba.dtype and np.array_equal(ref_rgba, test_rgba))

    if bit_exact:
        return QualityReport(
            ssim=1.0,
            dssim=0.0,
            psnr=float("inf"),
            bit_exact=True,
            ms_ssim=1.0,
            delta_e_mean=0.0,
            delta_e_p95=0.0,
        )

    ssim = compute_ssim(ref_rgba, test_rgba)
    ms_ssim = compute_ms_ssim(ref_rgba, test_rgba)
    de_mean, de_p95 = compute_ciede2000_stats(ref_rgba, test_rgba)
    dssim = (1.0 - ssim) / 2.0
    mse = float(np.mean((_to_float01(ref_rgba) - _to_float01(test_rgba)) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))
    return QualityReport(
        ssim=ssim,
        dssim=dssim,
        psnr=psnr,
        bit_exact=False,
        ms_ssim=ms_ssim,
        delta_e_mean=de_mean,
        delta_e_p95=de_p95,
    )
