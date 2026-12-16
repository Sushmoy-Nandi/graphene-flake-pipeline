"""Unit tests for physics-aware optical contrast preprocessing."""

import numpy as np

from graphene_pipeline.preprocessing import (
    compute_optical_contrast,
    estimate_substrate_background,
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
