"""Physics-aware preprocessing: flat-field correction and relative RGB optical contrast."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _validate_rgb_image(image_rgb: np.ndarray) -> np.ndarray:
    """Validate that an image is a non-empty 3-channel (H, W, 3) array and cast to float32."""
    img = np.asarray(image_rgb)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel RGB image of shape (H, W, 3), got shape {img.shape}."
        )
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(
            f"Image spatial dimensions must be non-empty, got shape {img.shape}."
        )
    return img.astype(np.float32, copy=False)


def _validate_sigma(sigma: float) -> float:
    """Validate that Gaussian smoothing scale sigma is a finite positive number."""
    if isinstance(sigma, (bool, np.bool_)) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be a finite positive number, got {sigma!r}.")
    return float(sigma)


def _validate_eps(eps: float) -> float:
    """Validate that numerical stability epsilon is a finite strictly positive number."""
    if isinstance(eps, (bool, np.bool_)) or not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be a finite positive number, got {eps!r}.")
    return float(eps)


def estimate_substrate_background(image_rgb: np.ndarray) -> np.ndarray:
    """Estimate per-channel substrate RGB intensity using the spatial median.

    Args:
        image_rgb: RGB microscopy image of shape (H, W, 3) in float or integer format.

    Returns:
        Per-channel background intensity array of shape (3,) with dtype float32.

    Raises:
        ValueError: If ``image_rgb`` does not have shape (H, W, 3) with non-empty
            spatial dimensions.
    """
    img = _validate_rgb_image(image_rgb)
    return np.median(img.reshape(-1, 3), axis=0).astype(np.float32, copy=False)


def flat_field_correct(
    image_rgb: np.ndarray,
    sigma: float = 50.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Remove smooth microscope illumination gradients and vignetting via flat-field division.

    Estimates the slowly varying illumination field ``L(x, y, c)`` per RGB channel using a
    spatial Gaussian filter, divides the image by ``L(x, y, c)``, and rescales each channel
    back to its original spatial median intensity so physical substrate intensity and
    relative optical contrast ratios are preserved.

    Note:
        Unmasked Gaussian smoothing can introduce halos near high-contrast bulk graphite
        crystals on already flat-field-calibrated microscopes; therefore, leaving
        ``apply_flat_field=False`` in :func:`compute_optical_contrast` is recommended
        unless noticeable illumination gradients or vignetting are present.

    Args:
        image_rgb: RGB microscopy image of shape (H, W, 3) in float or integer format.
        sigma: Spatial standard deviation (in pixels) of the Gaussian filter used to
            estimate the smooth illumination field. Must be strictly positive.
        eps: Small strictly positive constant added for numerical stability during division.

    Returns:
        Flat-field corrected RGB image of shape (H, W, 3) with dtype float32.

    Raises:
        ValueError: If ``image_rgb`` is not a non-empty (H, W, 3) array, ``sigma <= 0``
            (or non-finite/boolean), or ``eps <= 0`` (or non-finite/boolean).
    """
    img = _validate_rgb_image(image_rgb)
    sigma_val = _validate_sigma(sigma)
    eps_val = _validate_eps(eps)

    illumination = gaussian_filter(img, sigma=(sigma_val, sigma_val, 0.0))
    normalized = img / (illumination + eps_val)

    orig_median = estimate_substrate_background(img)
    norm_median = estimate_substrate_background(normalized)
    safe_norm_median = np.where(np.abs(norm_median) > eps_val, norm_median, 1.0)
    corrected = normalized * (orig_median / safe_norm_median)[None, None, :]
    return corrected.astype(np.float32, copy=False)


def compute_optical_contrast(
    image_rgb: np.ndarray,
    apply_flat_field: bool = False,
    sigma: float = 50.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute relative RGB optical contrast: ``C_c = (I_bg - I_flake) / (I_bg + eps)``.

    Normalizing by substrate intensity reduces sensitivity to illumination shifts
    and minor SiO2 oxide thickness variations across chips. When ``apply_flat_field``
    is enabled, spatially varying illumination gradients are removed via
    :func:`flat_field_correct` prior to contrast extraction.

    Args:
        image_rgb: RGB microscopy image of shape (H, W, 3) in float or integer format.
        apply_flat_field: Whether to apply :func:`flat_field_correct` before computing
            optical contrast. Defaults to ``False`` for backward compatibility.
        sigma: Spatial Gaussian standard deviation (in pixels) passed to
            :func:`flat_field_correct`. Must be strictly positive.
        eps: Small strictly positive constant added to the denominator for stability.

    Returns:
        Relative RGB optical contrast array of shape (H, W, 3) with dtype float32.

    Raises:
        ValueError: If ``image_rgb`` is not a non-empty (H, W, 3) array, ``sigma <= 0``
            (or non-finite/boolean), or ``eps <= 0`` (or non-finite/boolean).
    """
    img = _validate_rgb_image(image_rgb)
    sigma_val = _validate_sigma(sigma)
    eps_val = _validate_eps(eps)

    if apply_flat_field:
        img = flat_field_correct(img, sigma=sigma_val, eps=eps_val)

    bg = estimate_substrate_background(img)
    contrast = (bg[None, None, :] - img) / (bg[None, None, :] + eps_val)
    return contrast.astype(np.float32, copy=False)
