"""Physics-aware preprocessing: flat-field correction and relative RGB optical contrast."""

from __future__ import annotations

import numpy as np


def estimate_substrate_background(image_rgb: np.ndarray) -> np.ndarray:
    """Estimate per-channel substrate RGB intensity using the spatial median.

    Args:
        image_rgb: RGB microscopy image of shape (H, W, 3) in float or uint8.

    Returns:
        Per-channel background intensity array of shape (3,).
    """
    img = image_rgb.astype(np.float32)
    return np.median(img.reshape(-1, 3), axis=0)


def compute_optical_contrast(image_rgb: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute relative RGB optical contrast: C_c = (I_bg - I_flake) / I_bg.

    Normalizing by substrate intensity reduces sensitivity to illumination shifts
    and minor SiO2 oxide thickness variations across chips.
    """
    img = image_rgb.astype(np.float32)
    bg = estimate_substrate_background(img)
    return (bg[None, None, :] - img) / (bg[None, None, :] + eps)
