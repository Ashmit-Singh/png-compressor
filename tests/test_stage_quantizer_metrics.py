"""Unit tests for Stage 5 (perceptual quantization) and Stage 9 (SSIM/DSSIM metrics)."""

from __future__ import annotations

import numpy as np

from pngc.engine.metrics import compute_ssim, evaluate_quality
from pngc.engine.quantizer import quantize_single, quantize_to_target


def _make_textured_scene_with_alpha(w: int = 128, h: int = 128) -> np.ndarray:
    """Create a realistic mixed scene (sky/foreground bands + UI panels + alpha) for quantization."""
    x = np.linspace(0, 3.0 * np.pi, w, dtype=np.float32)
    y = np.linspace(0, 3.0 * np.pi, h, dtype=np.float32)[:, None]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    base = 128 + 70 * np.sin(x[None, :] * 0.6 + y * 0.4)
    rgba[:, :, 0] = np.clip(base + 25 * np.cos(y), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(base + 15 * np.sin(x[None, :]), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(base - 20 * np.cos(y * 0.5), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    # UI-like solid panels + transparent cutout + soft alpha edge
    rgba[10:40, 10:50] = (30, 144, 255, 255)
    rgba[50:80, 20:70] = (240, 240, 245, 255)
    rgba[:16, :16, 3] = 0
    rgba[16:32, 60:90, 3] = 160
    return rgba


def test_ssim_identical_and_degraded() -> None:
    img = _make_textured_scene_with_alpha(64, 64)
    rep_exact = evaluate_quality(img, img.copy())
    assert rep_exact.bit_exact is True
    assert rep_exact.ssim == 1.0
    assert rep_exact.dssim == 0.0

    noisy = img.copy()
    noisy[:, :, 0] = np.clip(noisy[:, :, 0].astype(np.int16) + 40, 0, 255).astype(np.uint8)
    rep_deg = evaluate_quality(img, noisy)
    assert rep_deg.bit_exact is False
    assert 0.0 <= rep_deg.ssim < 0.99
    assert rep_deg.dssim > 0.0


def test_quantize_single_and_dithering() -> None:
    img = _make_textured_scene_with_alpha(96, 96)
    q_nodither = quantize_single(img, max_colors=64, dithering=0.0)
    q_dither = quantize_single(img, max_colors=64, dithering=0.6)
    assert q_nodither.palette_colors <= 64
    assert q_dither.palette_colors <= 64
    assert q_nodither.reduced.color_type == 3
    assert q_nodither.ssim > 0.85
    assert q_dither.ssim > 0.80
    # Transparent corner must remain fully transparent
    assert np.all(q_dither.reconstructed_rgba[:16, :16, 3] == 0)


def test_quantize_to_target_respects_floor() -> None:
    img = _make_textured_scene_with_alpha(96, 96)
    res_90 = quantize_to_target(img, quality_target=0.90, max_colors=256)
    assert res_90 is not None
    assert res_90.ssim >= 0.90

    res_95 = quantize_to_target(img, quality_target=0.95, max_colors=256)
    assert res_95 is not None
    assert res_95.ssim >= 0.95

    # Unreachable quality target with 2 colors must return None (triggering lossless fallback)
    res_impossible = quantize_to_target(img, quality_target=0.9999, max_colors=2)
    assert res_impossible is None
    assert compute_ssim(img, img) == 1.0


def test_ms_ssim_and_ciede2000_metrics() -> None:
    from pngc.engine.metrics import compute_ciede2000_stats, compute_ms_ssim

    img = _make_textured_scene_with_alpha(96, 96)
    exact = evaluate_quality(img, img.copy())
    assert exact.ms_ssim == 1.0
    assert exact.delta_e_mean == 0.0
    assert exact.delta_e_p95 == 0.0

    shifted = img.copy()
    shifted[:, :, 0] = np.clip(shifted[:, :, 0].astype(np.int16) + 35, 0, 255).astype(np.uint8)
    deg = evaluate_quality(img, shifted)
    assert deg.bit_exact is False
    assert 0.0 <= deg.ms_ssim < 0.999
    assert deg.delta_e_mean > 0.5
    assert deg.delta_e_p95 >= deg.delta_e_mean
    assert compute_ms_ssim(img, img) == 1.0
    assert compute_ciede2000_stats(img, img) == (0.0, 0.0)
