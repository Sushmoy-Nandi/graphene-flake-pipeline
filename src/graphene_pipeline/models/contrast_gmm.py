"""Physics-based baseline: RGB optical contrast + Gaussian Mixture Model (GMM).

Implements a fast, interpretable, CPU-ready two-stage detector grounded in the
optical interference physics of exfoliated graphene on SiO2/Si substrates:

- **Stage A (Pixel-Level Contrast-GMM):** Fits a multi-component full-covariance
  Gaussian Mixture Model per foreground layer class (1L..4L) in 3D substrate-
  normalized relative RGB optical contrast space ``(C_R, C_G, C_B)``. Using
  ``n_components_per_class=2`` captures bimodal SiO2 substrate shifts (Blue-Teal
  vs. Violet-Purple). At inference, an exact Cauchy-Schwarz ellipsoid bounding-
  box pre-filter skips >98% of bare-substrate pixels before computing vectorized
  float32 Mahalanobis distances via precomputed Cholesky precision factors, and
  extracts per-class connected components (>= ``min_area_px``) so adjacent
  terraces (e.g., 1L touching 2L on one crystal) remain distinct candidates.
- **Stage B (Flake-Level Classifier):** Extracts interpretable physics and shape
  features (mean/std RGB contrast, contrast homogeneity, per-layer Mahalanobis
  distances and margin, per-layer GMM log-likelihoods, log-area, solidity,
  aspect ratio, and extent) for each Stage A proposal and fits a balanced
  ``StandardScaler + LogisticRegression`` classifier to reject non-graphene
  false positives (tape residue, dust, bulk edges) and refine layer labels.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.special import logsumexp
from skimage.measure import label as cc_label
from skimage.measure import regionprops
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from graphene_pipeline.preprocessing import (
    compute_optical_contrast,
    estimate_substrate_background,
)

_LOG_2PI_3D = float(3.0 * np.log(2.0 * np.pi))
_MAX_MAHAL_FEATURE = 100.0
_MIN_LOGLIK_FEATURE = -500.0
_MAX_LOGLIK_FEATURE = 50.0
_MAX_LOGLIK_PIXELS_PER_FLAKE = 512


@dataclass
class ContrastGMMConfig:
    """Configuration for the two-stage Contrast-GMM + Flake Classifier detector."""

    n_components_per_class: int = 2
    mahalanobis_threshold: float = 3.5
    min_area_px: int = 200
    max_pixels_per_class: int = 100000
    val_fraction: float = 0.20
    bg_b_min_valid: float = 70.0
    fp_prob_threshold: float = 0.50
    proposal_gt_iou_match: float = 0.30
    num_classes: int = 5
    pixel_size_um: float = 0.387
    apply_flat_field: bool = False
    flat_field_sigma: float = 50.0
    seed: int = 42
    reg_covar: float = 1e-5
    fit_erosion_px: int = 2
    fit_trim_percentile: float = 2.0

    def __post_init__(self) -> None:
        if self.n_components_per_class < 1:
            raise ValueError(
                f"n_components_per_class must be >= 1, got {self.n_components_per_class}."
            )
        if not np.isfinite(self.mahalanobis_threshold) or self.mahalanobis_threshold <= 0:
            raise ValueError(
                f"mahalanobis_threshold must be > 0, got {self.mahalanobis_threshold}."
            )
        if self.min_area_px < 1:
            raise ValueError(f"min_area_px must be >= 1, got {self.min_area_px}.")
        if self.max_pixels_per_class < 1:
            raise ValueError(
                f"max_pixels_per_class must be >= 1, got {self.max_pixels_per_class}."
            )
        if not (0.0 <= self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}.")
        if not (0.0 <= self.fp_prob_threshold <= 1.0):
            raise ValueError(
                f"fp_prob_threshold must be in [0, 1], got {self.fp_prob_threshold}."
            )
        if not (0.0 <= self.proposal_gt_iou_match <= 1.0):
            raise ValueError(
                f"proposal_gt_iou_match must be in [0, 1], got {self.proposal_gt_iou_match}."
            )
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}.")
        if not np.isfinite(self.pixel_size_um) or self.pixel_size_um <= 0:
            raise ValueError(f"pixel_size_um must be > 0, got {self.pixel_size_um}.")
        if not np.isfinite(self.flat_field_sigma) or self.flat_field_sigma <= 0:
            raise ValueError(
                f"flat_field_sigma must be > 0, got {self.flat_field_sigma}."
            )
        if not np.isfinite(self.reg_covar) or self.reg_covar <= 0:
            raise ValueError(f"reg_covar must be > 0, got {self.reg_covar}.")
        if self.fit_erosion_px < 0:
            raise ValueError(f"fit_erosion_px must be >= 0, got {self.fit_erosion_px}.")
        if not (0.0 <= self.fit_trim_percentile < 50.0):
            raise ValueError(
                f"fit_trim_percentile must be in [0, 50), got {self.fit_trim_percentile}."
            )

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> ContrastGMMConfig:
        """Build a ``ContrastGMMConfig`` from a full YAML config dict or flat dict."""
        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}

        if "contrast_gmm" in cfg and isinstance(cfg["contrast_gmm"], Mapping):
            gmm_cfg = cfg["contrast_gmm"]
            if "seed" in cfg:
                kwargs["seed"] = cfg["seed"]
            data_cfg = cfg.get("data")
            if isinstance(data_cfg, Mapping) and "pixel_size_um" in data_cfg:
                kwargs["pixel_size_um"] = data_cfg["pixel_size_um"]
            model_cfg = cfg.get("model")
            if isinstance(model_cfg, Mapping) and "num_classes" in model_cfg:
                kwargs["num_classes"] = model_cfg["num_classes"]
            prep_cfg = cfg.get("preprocessing")
            if isinstance(prep_cfg, Mapping):
                if "flat_field_correction" in prep_cfg:
                    kwargs["apply_flat_field"] = prep_cfg["flat_field_correction"]
                if "flat_field_sigma" in prep_cfg:
                    kwargs["flat_field_sigma"] = prep_cfg["flat_field_sigma"]
            for k, v in gmm_cfg.items():
                if k in valid_names:
                    kwargs[k] = v
        else:
            for k, v in cfg.items():
                if k in valid_names:
                    kwargs[k] = v

        return cls(**kwargs)


@dataclass
class FlakeCandidate:
    """Single Stage A candidate connected component with extracted Stage B features."""

    stage_a_class: int
    area_px: int
    area_um2: float
    bbox: tuple[int, int, int, int]
    mask_crop: np.ndarray
    centroid_x: float
    centroid_y: float
    contrast_r: float
    contrast_g: float
    contrast_b: float
    contrast_r_std: float
    contrast_g_std: float
    contrast_b_std: float
    solidity: float
    aspect_ratio: float
    extent: float
    features: np.ndarray


def _load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an RGB microscopy image safely using a context manager."""
    with Image.open(path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _load_semantic_mask(path: str | Path) -> np.ndarray:
    """Load a 2D uint8 semantic segmentation mask safely using a context manager."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D semantic mask at {path}, got shape {arr.shape}.")
    return arr.astype(np.uint8, copy=False)


def _sample_class_interior_contrast(
    contrast: np.ndarray,
    class_mask: np.ndarray,
    erosion_px: int,
) -> np.ndarray | None:
    """Extract interior contrast pixels of a binary class mask via cropped erosion.

    Eroding the polygon mask by ``erosion_px`` pixels removes mixed diffraction-edge
    and polygon-boundary pixels that otherwise inflate GMM tail components onto
    bare substrate. Falls back to smaller/no erosion for very narrow flakes.
    """
    rows = np.flatnonzero(class_mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(class_mask.any(axis=0))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1

    sub_mask = class_mask[r0:r1, c0:c1]
    selected = sub_mask

    if erosion_px > 0:
        # Pad with False border so cropped erosion matches full-image border_value=0
        for iters in (erosion_px, 1) if erosion_px > 1 else (1,):
            padded = np.pad(sub_mask, pad_width=iters, mode="constant", constant_values=False)
            eroded = binary_erosion(padded, iterations=iters)[iters:-iters, iters:-iters]
            if eroded.any():
                selected = eroded
                break

    return contrast[r0:r1, c0:c1][selected]


class ContrastGMMDetector:
    """Two-stage physics Contrast-GMM pixel proposer + flake-level classifier."""

    def __init__(self, config: ContrastGMMConfig | None = None) -> None:
        self.config: ContrastGMMConfig = config if config is not None else ContrastGMMConfig()
        self.gmms_: dict[int, GaussianMixture] = {}
        self.fitted_classes_: list[int] = []
        self.classifier_: Pipeline | None = None
        self.feature_names_: list[str] = self._build_feature_names()
        self.fit_summary_: dict[str, Any] = {}
        self.is_fitted_: bool = False

        # Precomputed vectorized Stage A / Stage B arrays populated by _build_gmm_cache()
        self._comp_classes: np.ndarray = np.empty(0, dtype=np.uint8)
        self._comp_means_f32: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._comp_prec_chol_f32: np.ndarray = np.empty((0, 3, 3), dtype=np.float32)
        self._comp_means_f64: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._comp_diag_std_f64: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._class_gmm_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._fallback_single_class_: int | None = None

    def _build_feature_names(self) -> list[str]:
        fg_classes = range(1, self.config.num_classes)
        names = [
            "contrast_r_mean",
            "contrast_g_mean",
            "contrast_b_mean",
            "contrast_r_std",
            "contrast_g_std",
            "contrast_b_std",
            "contrast_homogeneity",
        ]
        names.extend(f"mahal_class_{c}" for c in fg_classes)
        names.append("mahal_margin")
        names.extend(f"loglik_class_{c}" for c in fg_classes)
        names.extend(["log1p_area_px", "solidity", "aspect_ratio", "extent"])
        return names

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                "ContrastGMMDetector must be fitted via fit() before calling "
                "predict() or score_proposals()."
            )

    def _build_gmm_cache(self) -> None:
        """Pack fitted per-class GMM parameters into contiguous arrays for fast inference."""
        comp_classes: list[int] = []
        comp_means: list[np.ndarray] = []
        comp_prec_chols: list[np.ndarray] = []
        comp_diag_stds: list[np.ndarray] = []
        class_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for cls_id in sorted(self.gmms_.keys()):
            gmm = self.gmms_[cls_id]
            means = np.asarray(gmm.means_, dtype=np.float64)
            covs = np.asarray(gmm.covariances_, dtype=np.float64)
            prec_chols = np.asarray(gmm.precisions_cholesky_, dtype=np.float64)
            weights = np.asarray(gmm.weights_, dtype=np.float64)

            # Diagonal of upper-triangular precisions_cholesky_ gives log|Sigma^{-1/2}|
            log_det = np.sum(
                np.log(np.maximum(np.abs(np.diagonal(prec_chols, axis1=1, axis2=2)), 1e-300)),
                axis=1,
            )
            log_weights = np.log(np.maximum(weights, 1e-300))
            class_cache[cls_id] = (means, prec_chols, log_det, log_weights)

            for m in range(means.shape[0]):
                comp_classes.append(cls_id)
                comp_means.append(means[m])
                comp_prec_chols.append(prec_chols[m])
                diag_var = np.maximum(np.diag(covs[m]), 0.0)
                comp_diag_stds.append(np.sqrt(diag_var))

        self._comp_classes = np.asarray(comp_classes, dtype=np.uint8)
        self._comp_means_f64 = np.asarray(comp_means, dtype=np.float64)
        self._comp_diag_std_f64 = np.asarray(comp_diag_stds, dtype=np.float64)
        self._comp_means_f32 = self._comp_means_f64.astype(np.float32)
        self._comp_prec_chol_f32 = np.asarray(comp_prec_chols, dtype=np.float32)
        self._class_gmm_cache = class_cache

    def _compute_exact_union_bbox(
        self, mahalanobis_threshold: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute an exact float32 axis-aligned bounding box covering all GMM ellipsoids.

        By Cauchy-Schwarz, any x satisfying (x - mu)^T Sigma^{-1} (x - mu) <= tau^2
        must satisfy |x_k - mu_k| <= tau * sqrt(Sigma_{kk}) for each channel k.
        Adding a tiny relative+absolute safety margin (1e-4) absorbs float32 rounding
        without affecting pruning efficiency.
        """
        tau = float(mahalanobis_threshold)
        half_width = (tau * (1.0 + 1e-4)) * self._comp_diag_std_f64 + 1e-4
        box_min_f64 = np.min(self._comp_means_f64 - half_width, axis=0)
        box_max_f64 = np.max(self._comp_means_f64 + half_width, axis=0)
        # Round outward in float32 so cast bounds are strictly a superset
        box_min = np.nextafter(box_min_f64.astype(np.float32), np.float32(-np.inf))
        box_max = np.nextafter(box_max_f64.astype(np.float32), np.float32(np.inf))
        return box_min, box_max

    def _score_pixels_stage_a_sparse(
        self,
        contrast: np.ndarray,
        mahalanobis_threshold: float,
        *,
        use_bbox_prefilter: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score foreground pixels in Stage A and return (flat_indices, class_ids)."""
        n_comp = self._comp_classes.shape[0]
        if n_comp == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)

        contrast_f32 = np.asarray(contrast, dtype=np.float32)
        flat_contrast = contrast_f32.reshape(-1, 3)

        if use_bbox_prefilter:
            box_min, box_max = self._compute_exact_union_bbox(mahalanobis_threshold)
            # Filter on the channel furthest from bare substrate (0.0) first
            dist_from_zero = np.maximum(np.maximum(box_min, -box_max), 0.0)
            if float(dist_from_zero.max()) > 0.0:
                best_ch = int(np.argmax(dist_from_zero))
            else:
                best_ch = int(np.argmin(box_max - box_min))

            ch_vals = contrast_f32[:, :, best_ch]
            mask_ch = ch_vals >= box_min[best_ch]
            np.less_equal(ch_vals, box_max[best_ch], where=mask_ch, out=mask_ch)
            flat_idx = np.flatnonzero(mask_ch)
            if flat_idx.size == 0:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)

            pts = flat_contrast[flat_idx]
            other_chs = [ch for ch in (0, 1, 2) if ch != best_ch]
            c_a, c_b = other_chs[0], other_chs[1]
            in_box = (
                (pts[:, c_a] >= box_min[c_a])
                & (pts[:, c_a] <= box_max[c_a])
                & (pts[:, c_b] >= box_min[c_b])
                & (pts[:, c_b] <= box_max[c_b])
            )
            flat_idx = flat_idx[in_box]
            if flat_idx.size == 0:
                return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)
            pts = pts[in_box]
        else:
            flat_idx = np.arange(flat_contrast.shape[0], dtype=np.intp)
            pts = flat_contrast

        m_pts = pts.shape[0]
        min_d2 = np.full(m_pts, np.inf, dtype=np.float32)
        best_cls = np.zeros(m_pts, dtype=np.uint8)
        tau2 = np.float32(float(mahalanobis_threshold) ** 2)

        for j in range(n_comp):
            diff = pts - self._comp_means_f32[j]
            whitened = diff @ self._comp_prec_chol_f32[j]
            d2 = (
                whitened[:, 0] * whitened[:, 0]
                + whitened[:, 1] * whitened[:, 1]
                + whitened[:, 2] * whitened[:, 2]
            )
            better = d2 < min_d2
            if np.any(better):
                min_d2[better] = d2[better]
                best_cls[better] = self._comp_classes[j]

        valid = min_d2 <= tau2
        return flat_idx[valid], best_cls[valid]

    def _score_pixels_stage_a(
        self,
        contrast: np.ndarray,
        mahalanobis_threshold: float,
        *,
        use_bbox_prefilter: bool = True,
    ) -> np.ndarray:
        """Compute the full (H, W) uint8 Stage A pixel-level semantic mask."""
        self._check_is_fitted()
        h, w = contrast.shape[:2]
        valid_idx, valid_cls = self._score_pixels_stage_a_sparse(
            contrast,
            mahalanobis_threshold,
            use_bbox_prefilter=use_bbox_prefilter,
        )
        stage_a_mask = np.zeros((h, w), dtype=np.uint8)
        if valid_idx.size > 0:
            stage_a_mask.ravel()[valid_idx] = valid_cls
        return stage_a_mask

    def _extract_candidate_features(
        self,
        comp_pixels: np.ndarray,
        area_px: int,
        solidity: float,
        aspect_ratio: float,
        extent: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract interpretable Stage B physics + geometry feature vector."""
        pts = np.asarray(comp_pixels, dtype=np.float64)
        mean_rgb = pts.mean(axis=0)
        std_rgb = pts.std(axis=0)
        homogeneity = float(np.sqrt(np.dot(std_rgb, std_rgb)))

        # Deterministic strided subsample for fast component-level GMM log-likelihoods
        n_pix = pts.shape[0]
        if n_pix > _MAX_LOGLIK_PIXELS_PER_FLAKE:
            step = max(1, n_pix // _MAX_LOGLIK_PIXELS_PER_FLAKE)
            ll_pts = pts[::step]
        else:
            ll_pts = pts

        fg_classes = range(1, self.config.num_classes)
        mahals: list[float] = []
        logliks: list[float] = []

        for cls_id in fg_classes:
            cache = self._class_gmm_cache.get(cls_id)
            if cache is None:
                mahals.append(_MAX_MAHAL_FEATURE)
                logliks.append(_MIN_LOGLIK_FEATURE)
                continue

            means, prec_chols, log_det, log_weights = cache
            n_m = means.shape[0]

            # Min Mahalanobis distance at component mean contrast
            best_d2 = np.inf
            weighted_log_probs = np.empty((ll_pts.shape[0], n_m), dtype=np.float64)
            for m in range(n_m):
                diff_mean = mean_rgb - means[m]
                y_mean = diff_mean @ prec_chols[m]
                d2_mean = float(np.dot(y_mean, y_mean))
                if d2_mean < best_d2:
                    best_d2 = d2_mean

                diff_pts = ll_pts - means[m]
                y_pts = diff_pts @ prec_chols[m]
                d2_pts = np.einsum("ij,ij->i", y_pts, y_pts)
                weighted_log_probs[:, m] = (
                    log_weights[m] - 0.5 * (_LOG_2PI_3D + d2_pts) + log_det[m]
                )

            mahal_val = float(np.clip(np.sqrt(max(best_d2, 0.0)), 0.0, _MAX_MAHAL_FEATURE))
            mean_ll = float(
                np.clip(
                    np.mean(logsumexp(weighted_log_probs, axis=1)),
                    _MIN_LOGLIK_FEATURE,
                    _MAX_LOGLIK_FEATURE,
                )
            )
            mahals.append(mahal_val)
            logliks.append(mean_ll)

        if len(mahals) >= 2:
            sorted_m = sorted(mahals)
            mahal_margin = float(sorted_m[1] - sorted_m[0])
        else:
            mahal_margin = 0.0

        feat = np.array(
            [
                float(mean_rgb[0]),
                float(mean_rgb[1]),
                float(mean_rgb[2]),
                float(std_rgb[0]),
                float(std_rgb[1]),
                float(std_rgb[2]),
                homogeneity,
                *mahals,
                mahal_margin,
                *logliks,
                float(np.log1p(area_px)),
                float(solidity),
                float(aspect_ratio),
                float(extent),
            ],
            dtype=np.float64,
        )
        return feat, mean_rgb, std_rgb

    def _propose_candidates(
        self,
        contrast: np.ndarray,
        mahalanobis_threshold: float,
    ) -> list[FlakeCandidate]:
        """Run Stage A Mahalanobis gating and per-class connected-component extraction."""
        _, w = contrast.shape[:2]
        valid_idx, valid_cls = self._score_pixels_stage_a_sparse(
            contrast,
            mahalanobis_threshold,
            use_bbox_prefilter=True,
        )
        if valid_idx.size == 0:
            return []

        min_area = self.config.min_area_px
        px_area_um2 = float(self.config.pixel_size_um**2)
        class_counts = np.bincount(valid_cls, minlength=self.config.num_classes)
        candidates: list[FlakeCandidate] = []

        for cls_id in range(1, self.config.num_classes):
            if int(class_counts[cls_id]) < min_area:
                continue

            idx_c = valid_idx[valid_cls == cls_id]
            rows_c, cols_c = np.divmod(idx_c, w)
            r_min, r_max = int(rows_c.min()), int(rows_c.max()) + 1
            c_min, c_max = int(cols_c.min()), int(cols_c.max()) + 1

            local_r = rows_c - r_min
            local_c = cols_c - c_min
            sub_mask = np.zeros((r_max - r_min, c_max - c_min), dtype=bool)
            sub_mask[local_r, local_c] = True

            labeled = cc_label(sub_mask, connectivity=2)
            # Extract component labels only at active foreground coordinates (skips ~99% zeros)
            lbl_vals = labeled[local_r, local_c]
            areas = np.bincount(lbl_vals)
            if areas.size <= 1 or int(areas[1:].max()) < min_area:
                continue

            kept_ids = np.flatnonzero(areas >= min_area)
            for comp_id in kept_ids:
                comp_int = int(comp_id)
                if comp_int == 0:
                    continue

                in_comp = lbl_vals == comp_int
                kr = local_r[in_comp]
                kc = local_c[in_comp]
                area_px = int(kr.size)

                sr0, sr1 = int(kr.min()), int(kr.max()) + 1
                sc0, sc1 = int(kc.min()), int(kc.max()) + 1
                r0, c0 = r_min + sr0, c_min + sc0
                r1, c1 = r_min + sr1, c_min + sc1

                mask_crop = np.zeros((sr1 - sr0, sc1 - sc0), dtype=bool)
                mask_crop[kr - sr0, kc - sc0] = True
                prop = regionprops(mask_crop.astype(np.uint8))[0]

                cy_local, cx_local = prop.centroid
                centroid_y = float(r0 + cy_local)
                centroid_x = float(c0 + cx_local)

                solidity = float(prop.solidity)
                extent = float(prop.extent)
                major = float(prop.axis_major_length)
                minor = float(prop.axis_minor_length)
                aspect_ratio = float(major / max(minor, 1.0))

                comp_pixels = contrast[r0:r1, c0:c1][mask_crop]
                features, mean_rgb, std_rgb = self._extract_candidate_features(
                    comp_pixels=comp_pixels,
                    area_px=area_px,
                    solidity=solidity,
                    aspect_ratio=aspect_ratio,
                    extent=extent,
                )

                candidates.append(
                    FlakeCandidate(
                        stage_a_class=cls_id,
                        area_px=area_px,
                        area_um2=float(area_px * px_area_um2),
                        bbox=(r0, c0, r1, c1),
                        mask_crop=mask_crop,
                        centroid_x=centroid_x,
                        centroid_y=centroid_y,
                        contrast_r=float(mean_rgb[0]),
                        contrast_g=float(mean_rgb[1]),
                        contrast_b=float(mean_rgb[2]),
                        contrast_r_std=float(std_rgb[0]),
                        contrast_g_std=float(std_rgb[1]),
                        contrast_b_std=float(std_rgb[2]),
                        solidity=solidity,
                        aspect_ratio=aspect_ratio,
                        extent=extent,
                        features=features,
                    )
                )

        return candidates

    def _label_training_proposals(
        self,
        candidates: Sequence[FlakeCandidate],
        gt_mask: np.ndarray,
    ) -> list[int]:
        """Assign ground-truth labels (0=FP, 1..K-1=layer) to Stage A proposals via IoU."""
        if not candidates:
            return []

        gt_labeled: dict[int, np.ndarray] = {}
        gt_areas: dict[int, np.ndarray] = {}
        present_classes = np.unique(gt_mask)
        for cls_id in present_classes:
            c_int = int(cls_id)
            if 1 <= c_int < self.config.num_classes:
                lbl = cc_label(gt_mask == c_int, connectivity=2)
                gt_labeled[c_int] = lbl
                gt_areas[c_int] = np.bincount(lbl.ravel())

        labels: list[int] = []
        iou_thresh = self.config.proposal_gt_iou_match

        for cand in candidates:
            if not gt_labeled:
                labels.append(0)
                continue

            r0, c0, r1, c1 = cand.bbox
            gt_crop = gt_mask[r0:r1, c0:c1]
            overlap_classes = np.unique(gt_crop[cand.mask_crop])

            best_iou = 0.0
            best_cls = 0
            for cls_val in overlap_classes:
                c_int = int(cls_val)
                if c_int not in gt_labeled:
                    continue
                lbl_crop = gt_labeled[c_int][r0:r1, c0:c1]
                ov_ids, ov_counts = np.unique(lbl_crop[cand.mask_crop], return_counts=True)
                areas_arr = gt_areas[c_int]
                for gt_id, inter in zip(ov_ids, ov_counts):
                    if int(gt_id) == 0:
                        continue
                    inter_int = int(inter)
                    union = cand.area_px + int(areas_arr[int(gt_id)]) - inter_int
                    iou = inter_int / union if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_cls = c_int

            labels.append(best_cls if best_iou >= iou_thresh else 0)

        return labels

    def fit(
        self,
        image_paths: Sequence[str | Path],
        mask_paths: Sequence[str | Path],
    ) -> ContrastGMMDetector:
        """Fit Stage A per-class Contrast-GMMs and Stage B flake-level classifier.

        Args:
            image_paths: Sequence of paths to RGB training microscopy images.
            mask_paths: Sequence of paths to corresponding uint8 semantic masks (0..4).

        Returns:
            Fitted ``ContrastGMMDetector`` instance.

        Raises:
            ValueError: If path lengths mismatch/are empty, no valid-substrate frames
                pass ``bg_b_min_valid``, or no foreground pixels exist.
        """
        if len(image_paths) != len(mask_paths):
            raise ValueError(
                f"image_paths ({len(image_paths)}) and mask_paths ({len(mask_paths)}) "
                "must have the same length."
            )
        if len(image_paths) == 0:
            raise ValueError("image_paths must be non-empty.")

        # ------------------------------------------------------------------
        # Stage A: Sample relative RGB contrast pixels from valid frames & fit GMMs
        # ------------------------------------------------------------------
        valid_pairs: list[tuple[Path, Path]] = []
        skipped_invalid_bg = 0
        class_pixel_chunks: dict[int, list[np.ndarray]] = {
            c: [] for c in range(1, self.config.num_classes)
        }

        for img_p, msk_p in zip(image_paths, mask_paths):
            img_path = Path(img_p)
            msk_path = Path(msk_p)
            image_rgb = _load_rgb_image(img_path)
            mask = _load_semantic_mask(msk_path)
            if mask.shape != image_rgb.shape[:2]:
                raise ValueError(
                    f"Image shape {image_rgb.shape[:2]} does not match mask shape "
                    f"{mask.shape} for {img_path.name}."
                )

            img_f32 = image_rgb.astype(np.float32, copy=False)
            bg = estimate_substrate_background(img_f32)
            if float(bg[2]) < self.config.bg_b_min_valid:
                skipped_invalid_bg += 1
                continue

            valid_pairs.append((img_path, msk_path))
            contrast = compute_optical_contrast(
                img_f32,
                apply_flat_field=self.config.apply_flat_field,
                sigma=self.config.flat_field_sigma,
            )

            present_classes = np.unique(mask)
            for cls_val in present_classes:
                cls_id = int(cls_val)
                if 1 <= cls_id < self.config.num_classes:
                    sampled = _sample_class_interior_contrast(
                        contrast,
                        mask == cls_id,
                        erosion_px=self.config.fit_erosion_px,
                    )
                    if sampled is not None and sampled.shape[0] > 0:
                        class_pixel_chunks[cls_id].append(sampled)

        if not valid_pairs:
            raise ValueError(
                f"No training images passed bg_b_min_valid={self.config.bg_b_min_valid}. "
                f"Skipped {skipped_invalid_bg} frame(s)."
            )

        rng = np.random.default_rng(self.config.seed)
        self.gmms_ = {}
        self.fitted_classes_ = []
        pixels_per_class: dict[int, int] = {}

        for cls_id in range(1, self.config.num_classes):
            chunks = class_pixel_chunks[cls_id]
            if not chunks:
                continue

            x_cls = np.concatenate(chunks, axis=0).astype(np.float64, copy=False)
            n_comp = min(self.config.n_components_per_class, x_cls.shape[0])

            # Trim extreme per-channel outlier tails before EM fitting
            if self.config.fit_trim_percentile > 0.0 and x_cls.shape[0] >= 50:
                p = self.config.fit_trim_percentile
                lo = np.percentile(x_cls, p, axis=0)
                hi = np.percentile(x_cls, 100.0 - p, axis=0)
                keep = np.all((x_cls >= lo) & (x_cls <= hi), axis=1)
                if int(keep.sum()) >= max(2, n_comp):
                    x_cls = x_cls[keep]

            if x_cls.shape[0] > self.config.max_pixels_per_class:
                choice = rng.choice(
                    x_cls.shape[0],
                    size=self.config.max_pixels_per_class,
                    replace=False,
                )
                x_cls = x_cls[choice]

            n_comp = min(self.config.n_components_per_class, x_cls.shape[0])
            gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="full",
                init_params="k-means++",
                n_init=2,
                reg_covar=self.config.reg_covar,
                random_state=self.config.seed + cls_id,
            )
            gmm.fit(x_cls)
            self.gmms_[cls_id] = gmm
            self.fitted_classes_.append(cls_id)
            pixels_per_class[cls_id] = int(x_cls.shape[0])

        if not self.gmms_:
            raise ValueError(
                "No foreground pixels (classes 1..num_classes-1) found in valid training masks."
            )

        self._build_gmm_cache()

        # ------------------------------------------------------------------
        # Stage B: Generate Stage A training proposals and fit flake classifier
        # ------------------------------------------------------------------
        proposal_features: list[np.ndarray] = []
        proposal_labels: list[int] = []

        for img_path, msk_path in valid_pairs:
            image_rgb = _load_rgb_image(img_path)
            mask = _load_semantic_mask(msk_path)
            contrast = compute_optical_contrast(
                image_rgb.astype(np.float32, copy=False),
                apply_flat_field=self.config.apply_flat_field,
                sigma=self.config.flat_field_sigma,
            )
            candidates = self._propose_candidates(
                contrast,
                mahalanobis_threshold=self.config.mahalanobis_threshold,
            )
            if not candidates:
                continue

            labels = self._label_training_proposals(candidates, mask)
            for cand, lbl in zip(candidates, labels):
                proposal_features.append(cand.features)
                proposal_labels.append(lbl)

        self.classifier_ = None
        self._fallback_single_class_ = None

        if proposal_features:
            x_prop = np.vstack(proposal_features)
            y_prop = np.asarray(proposal_labels, dtype=np.int64)
            unique_y = np.unique(y_prop)
            if unique_y.size >= 2:
                clf = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LogisticRegression(
                                class_weight="balanced",
                                max_iter=1000,
                                random_state=self.config.seed,
                            ),
                        ),
                    ]
                )
                clf.fit(x_prop, y_prop)
                self.classifier_ = clf
            else:
                self._fallback_single_class_ = int(unique_y[0])

        label_counts: dict[int, int] = {}
        for lbl in proposal_labels:
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        self.fit_summary_ = {
            "num_images_total": len(image_paths),
            "num_images_valid": len(valid_pairs),
            "num_images_skipped_invalid_bg": skipped_invalid_bg,
            "fitted_classes": list(self.fitted_classes_),
            "pixels_per_class": pixels_per_class,
            "num_stage_b_proposals": len(proposal_labels),
            "stage_b_label_counts": label_counts,
            "stage_b_fitted": self.classifier_ is not None,
        }
        self.is_fitted_ = True
        return self

    def _predict_proposal_probs(self, candidates: Sequence[FlakeCandidate]) -> np.ndarray:
        """Compute full (N, num_classes) class probabilities for Stage A proposals."""
        n = len(candidates)
        num_classes = self.config.num_classes
        full_probs = np.zeros((n, num_classes), dtype=np.float64)
        if n == 0:
            return full_probs

        if self.classifier_ is not None:
            x_prop = np.vstack([c.features for c in candidates])
            proba = self.classifier_.predict_proba(x_prop)
            for col_idx, cls_id in enumerate(self.classifier_.classes_):
                full_probs[:, int(cls_id)] = proba[:, col_idx]
            return full_probs

        if self._fallback_single_class_ is not None:
            full_probs[:, self._fallback_single_class_] = 1.0
            return full_probs

        # Fallback when Stage B had zero training proposals: softmax over -0.5 * d_M^2
        fg_offset = 7  # start of mahal_class_1..K-1 in feature vector
        n_fg = num_classes - 1
        for i, cand in enumerate(candidates):
            mahals = cand.features[fg_offset : fg_offset + n_fg]
            logits = -0.5 * (mahals**2)
            logits -= float(np.max(logits))
            exps = np.exp(logits)
            full_probs[i, 1:] = exps / float(np.sum(exps))
        return full_probs

    def _recover_substrate_background(
        self,
        img_f32: np.ndarray,
        contrast: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Recover per-channel substrate background already computed by compute_optical_contrast.

        Avoids running a second full-image ``np.median`` pass during inference when
        ``apply_flat_field=False``, falling back to ``estimate_substrate_background``
        whenever flat-fielding is enabled or no sampled pixel is near substrate.
        """
        if self.config.apply_flat_field:
            return estimate_substrate_background(img_f32)

        h, w = img_f32.shape[:2]
        step_r = max(1, h // 48)
        step_c = max(1, w // 48)
        i_sub = img_f32[::step_r, ::step_c, :].reshape(-1, 3)
        c_sub = contrast[::step_r, ::step_c, :].reshape(-1, 3)

        bg = np.empty(3, dtype=np.float32)
        for ch in range(3):
            idx = int(np.argmin(np.abs(c_sub[:, ch])))
            c_val = float(c_sub[idx, ch])
            if not np.isfinite(c_val) or abs(c_val) >= 0.5:
                return estimate_substrate_background(img_f32)
            i_val = float(i_sub[idx, ch])
            bg[ch] = np.float32((i_val + eps * c_val) / (1.0 - c_val))
        return bg

    def score_proposals(
        self,
        image_rgb: np.ndarray,
        *,
        mahalanobis_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run Stage A proposal generation and Stage B scoring without FP thresholding.

        Separating proposal scoring from ``fp_prob_threshold`` filtering lets
        validation sweeps evaluate many confidence thresholds in milliseconds
        without re-running pixel-level Stage A inference.
        """
        self._check_is_fitted()
        t0 = time.perf_counter()

        tau = (
            self.config.mahalanobis_threshold
            if mahalanobis_threshold is None
            else float(mahalanobis_threshold)
        )
        if not np.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"mahalanobis_threshold must be > 0, got {tau}.")

        img_arr = np.asarray(image_rgb)
        if img_arr.ndim == 3 and img_arr.shape[2] == 3 and img_arr.shape[0] > 0 and img_arr.shape[1] > 0:
            img_for_prep = img_arr.astype(np.float32, copy=False)
        else:
            img_for_prep = img_arr

        contrast = compute_optical_contrast(
            img_for_prep,
            apply_flat_field=self.config.apply_flat_field,
            sigma=self.config.flat_field_sigma,
        )
        bg = self._recover_substrate_background(img_for_prep, contrast)
        bg_rgb = (float(bg[0]), float(bg[1]), float(bg[2]))
        bg_valid = bool(bg[2] >= self.config.bg_b_min_valid)

        candidates = self._propose_candidates(contrast, mahalanobis_threshold=tau)
        probs = self._predict_proposal_probs(candidates)

        proposals: list[dict[str, Any]] = []
        for cand, p_vec in zip(candidates, probs):
            fg_probs = p_vec[1:]
            best_fg_idx = int(np.argmax(fg_probs))
            best_layer = 1 + best_fg_idx
            confidence = float(fg_probs[best_fg_idx])
            p_fg = float(1.0 - p_vec[0])

            proposals.append(
                {
                    "class_id": best_layer,
                    "confidence": confidence,
                    "p_fg": p_fg,
                    "class_probs": [float(v) for v in p_vec],
                    "area_px": cand.area_px,
                    "area_um2": cand.area_um2,
                    "bbox": cand.bbox,
                    "mask_crop": cand.mask_crop,
                    "centroid_x": cand.centroid_x,
                    "centroid_y": cand.centroid_y,
                    "contrast_r": cand.contrast_r,
                    "contrast_g": cand.contrast_g,
                    "contrast_b": cand.contrast_b,
                }
            )

        proposals.sort(key=lambda d: (d["confidence"], d["p_fg"], d["area_px"]), reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "image_shape": (int(contrast.shape[0]), int(contrast.shape[1])),
            "proposals": proposals,
            "all_candidates": len(candidates),
            "bg_rgb": bg_rgb,
            "bg_valid": bg_valid,
            "latency_ms": float(latency_ms),
        }

    def filter_scored_proposals(
        self,
        scored: Mapping[str, Any],
        *,
        fp_prob_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Apply Stage B foreground confidence threshold and paint final semantic mask."""
        t0 = time.perf_counter()
        thresh = (
            self.config.fp_prob_threshold
            if fp_prob_threshold is None
            else float(fp_prob_threshold)
        )
        if not np.isfinite(thresh) or not (0.0 <= thresh <= 1.0):
            raise ValueError(f"fp_prob_threshold must be in [0, 1], got {thresh}.")

        h, w = scored["image_shape"]
        pred_mask = np.zeros((h, w), dtype=np.uint8)
        accepted = [inst for inst in scored["proposals"] if inst["p_fg"] >= thresh]

        # Paint in ascending confidence order so higher confidence strictly wins overlaps
        for inst in sorted(accepted, key=lambda d: (d["confidence"], d["p_fg"], d["area_px"])):
            r0, c0, r1, c1 = inst["bbox"]
            pred_mask[r0:r1, c0:c1][inst["mask_crop"]] = np.uint8(inst["class_id"])

        accepted.sort(key=lambda d: (d["confidence"], d["p_fg"], d["area_px"]), reverse=True)
        filter_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "pred_mask": pred_mask,
            "pred_instances": accepted,
            "all_candidates": int(scored["all_candidates"]),
            "bg_rgb": scored["bg_rgb"],
            "bg_valid": bool(scored["bg_valid"]),
            "latency_ms": float(scored["latency_ms"]) + float(filter_ms),
        }

    def predict(
        self,
        image_rgb: np.ndarray,
        *,
        mahalanobis_threshold: float | None = None,
        fp_prob_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run full Stage A + Stage B graphene flake detection on an RGB frame.

        Args:
            image_rgb: RGB microscopy image of shape ``(H, W, 3)``.
            mahalanobis_threshold: Optional override for Stage A Mahalanobis gating radius.
            fp_prob_threshold: Optional override for Stage B foreground probability cutoff.

        Returns:
            Dictionary containing ``pred_mask`` (uint8 ``(H, W)``), ``pred_instances``,
            ``all_candidates``, ``bg_rgb``, ``bg_valid``, and ``latency_ms``.
        """
        self._check_is_fitted()
        scored = self.score_proposals(
            image_rgb,
            mahalanobis_threshold=mahalanobis_threshold,
        )
        return self.filter_scored_proposals(
            scored,
            fp_prob_threshold=fp_prob_threshold,
        )

    def save(self, path: str | Path) -> Path:
        """Persist the detector to disk using ``joblib``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ContrastGMMDetector:
        """Load a persisted ``ContrastGMMDetector`` from disk."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(
                f"Expected a {cls.__name__} object at {path}, got {type(obj).__name__}."
            )
        return obj
