"""Unit tests for physics-aware optical contrast preprocessing."""

import numpy as np
import pytest

from graphene_pipeline.preprocessing import (
    compute_optical_contrast,
    estimate_substrate_background,
    flat_field_correct,
)


def test_optical_contrast_zero_on_uniform_substrate() -> None:
    img = np.full((64, 64, 3), [120, 140, 160], dtype=np.uint8)
    contrast = compute_optical_contrast(img)
    assert contrast.shape == (64, 64, 3)
    assert np.allclose(contrast, 0.0, atol=1e-5)


def test_optical_contrast_positive_for_darker_flake() -> None:
    img = np.full((64, 64, 3), [100, 100, 100], dtype=np.uint8)
    img[20:30, 20:30, :] = 90  # 10% darker flake on uniform substrate
    bg = estimate_substrate_background(img)
    assert np.allclose(bg, [100.0, 100.0, 100.0])
    contrast = compute_optical_contrast(img)
    assert np.allclose(contrast[25, 25], [0.1, 0.1, 0.1], atol=1e-4)


def test_flat_field_correct_removes_illumination_gradient() -> None:
    height, width = 256, 256
    yy, xx = np.mgrid[0:height, 0:width]

    # Smooth linear illumination ramp combined with radial microscope vignetting
    linear_ramp = 0.8 + 0.4 * (xx / (width - 1))
    norm_y = (yy - height / 2.0) / (height / 2.0)
    norm_x = (xx - width / 2.0) / (width / 2.0)
    vignette = 1.0 - 0.25 * (norm_x**2 + norm_y**2) / 2.0
    illumination = (linear_ramp * vignette).astype(np.float32)

    substrate_rgb = np.array([120.0, 140.0, 160.0], dtype=np.float32)
    uneven_chip = substrate_rgb[None, None, :] * illumination[:, :, None]

    corrected = flat_field_correct(uneven_chip, sigma=25.0)

    assert corrected.shape == uneven_chip.shape
    assert corrected.dtype == np.float32

    # Per-channel spatial median intensity is preserved
    orig_median = estimate_substrate_background(uneven_chip)
    corr_median = estimate_substrate_background(corrected)
    assert np.allclose(corr_median, orig_median, rtol=1e-5, atol=1e-4)

    # Illumination non-uniformity is drastically reduced across the chip and nearly flat in the interior
    raw_std = uneven_chip.std(axis=(0, 1))
    corr_std = corrected.std(axis=(0, 1))
    assert np.all(corr_std < 0.25 * raw_std)

    interior = corrected[64:-64, 64:-64, :]
    interior_rel_std = interior.std(axis=(0, 1)) / orig_median
    assert np.all(interior_rel_std < 0.005)


def test_flat_field_contrast_recovers_dark_flake_under_uneven_illumination() -> None:
    height, width = 256, 256
    _, xx = np.mgrid[0:height, 0:width]

    # Strong left-to-right linear illumination gradient (0.7x to 1.3x)
    gradient = (0.7 + 0.6 * (xx / (width - 1))).astype(np.float32)
    substrate_rgb = np.array([120.0, 145.0, 165.0], dtype=np.float32)
    chip = substrate_rgb[None, None, :] * gradient[:, :, None]

    # Place a small dark graphene-like flake in the brighter right half of the chip
    true_contrast = np.array([0.10, 0.15, 0.08], dtype=np.float32)
    chip[120:134, 170:184, :] *= (1.0 - true_contrast)[None, None, :]

    # Without flat-field correction, uneven lighting severely biases the flake contrast
    raw_contrast = compute_optical_contrast(chip, apply_flat_field=False)
    raw_flake_contrast = raw_contrast[122:132, 172:182, :].mean(axis=(0, 1))
    assert np.all(np.abs(raw_flake_contrast - true_contrast) > 0.08)

    # With flat-field correction, true RGB optical contrast is accurately recovered
    ff_contrast = compute_optical_contrast(chip, apply_flat_field=True, sigma=30.0)
    assert ff_contrast.shape == chip.shape
    assert ff_contrast.dtype == np.float32

    ff_flake_contrast = ff_contrast[122:132, 172:182, :].mean(axis=(0, 1))
    assert np.allclose(ff_flake_contrast, true_contrast, atol=0.01)

    # Verify composability: explicit flat_field_correct + compute_optical_contrast matches flag
    manual_contrast = compute_optical_contrast(flat_field_correct(chip, sigma=30.0))
    assert np.allclose(ff_contrast, manual_contrast, atol=1e-6)


def test_flat_field_correct_preserves_uniform_and_zero_images() -> None:
    uniform = np.full((64, 64, 3), [110, 130, 150], dtype=np.uint8)
    corrected_uniform = flat_field_correct(uniform, sigma=15.0)
    assert corrected_uniform.dtype == np.float32
    assert np.allclose(corrected_uniform, uniform.astype(np.float32), atol=1e-5)

    zeros = np.zeros((32, 32, 3), dtype=np.uint8)
    corrected_zeros = flat_field_correct(zeros, sigma=10.0, eps=1e-6)
    assert corrected_zeros.dtype == np.float32
    assert not np.isnan(corrected_zeros).any()
    assert np.all(corrected_zeros == 0.0)

    contrast_zeros_raw = compute_optical_contrast(zeros, apply_flat_field=False, eps=1e-6)
    assert contrast_zeros_raw.dtype == np.float32
    assert not np.isnan(contrast_zeros_raw).any()
    assert np.all(contrast_zeros_raw == 0.0)

    contrast_zeros_ff = compute_optical_contrast(
        zeros, apply_flat_field=True, sigma=10.0, eps=1e-6
    )
    assert contrast_zeros_ff.dtype == np.float32
    assert not np.isnan(contrast_zeros_ff).any()
    assert np.all(contrast_zeros_ff == 0.0)


@pytest.mark.parametrize(
    "bad_shape",
    [
        (64, 64),          # 2D grayscale
        (64, 64, 1),       # single channel
        (64, 64, 4),       # RGBA
        (1, 64, 64, 3),    # 4D batch
        (0, 64, 3),        # empty spatial axis
    ],
)
def test_invalid_image_shape_raises_value_error(bad_shape: tuple[int, ...]) -> None:
    bad_img = np.zeros(bad_shape, dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        estimate_substrate_background(bad_img)
    with pytest.raises(ValueError, match="shape"):
        flat_field_correct(bad_img)
    with pytest.raises(ValueError, match="shape"):
        compute_optical_contrast(bad_img)


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -10.0, float("nan"), float("inf"), True, np.bool_(True)],
)
def test_invalid_sigma_raises_value_error(bad_sigma: float) -> None:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError, match="sigma"):
        flat_field_correct(img, sigma=bad_sigma)
    with pytest.raises(ValueError, match="sigma"):
        compute_optical_contrast(img, apply_flat_field=True, sigma=bad_sigma)
    with pytest.raises(ValueError, match="sigma"):
        compute_optical_contrast(img, apply_flat_field=False, sigma=bad_sigma)


@pytest.mark.parametrize(
    "bad_eps",
    [0.0, -1e-6, float("nan"), float("inf"), True, np.bool_(True)],
)
def test_invalid_eps_raises_value_error(bad_eps: float) -> None:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError, match="eps"):
        flat_field_correct(img, eps=bad_eps)
    with pytest.raises(ValueError, match="eps"):
        compute_optical_contrast(img, eps=bad_eps)
