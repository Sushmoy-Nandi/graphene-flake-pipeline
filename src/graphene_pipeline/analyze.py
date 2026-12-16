"""Flake characterization, physics-informed cleanliness scoring, and Raman/AFM ranker.

Transforms raw multi-class segmentation outputs (from either the Step 3 PyTorch U-Net
with full-frame probability maps or the Step 2 physics Contrast-GMM detector with
explicit instance predictions) into a structured lab-ready flake catalog and a
prioritized Top-K shortlist for Raman spectroscopy and AFM verification:

- :class:`AnalysisConfig`: Validated configuration dataclass supporting both full
  YAML experiment dicts (``configs/default.yaml``) and flat dictionaries.
- :class:`FlakeRecord`: Flat, JSON- and DataFrame-serializable characterization
  record capturing geometry, calibrated physical dimensions, optical contrast
  statistics, substrate regime, uncertainty, cleanliness, and Raman priority.
- :func:`classify_substrate_regime`: Classifies bare SiO2/Si substrate lighting
  regime (``"blue_teal"`` vs. ``"violet_purple"``) consistently with Step 2.
- :func:`compute_cleanliness_metrics`: Boundary-eroded interior optical contrast
  uniformity and outlier (glue residue / fold / bubble) fraction scoring.
- :func:`compute_flake_scores`: Smooth log-area score, compactness shape score,
  and weighted composite Raman/AFM verification priority score.
- :func:`extract_flakes_from_prediction`: Model-agnostic flake extractor compatible
  with both U-Net ``prob_map`` and Contrast-GMM ``pred_instances`` outputs.
- :func:`rank_raman_candidates`: Non-mutating, deterministic Top-K filter and ranker.
- :func:`flakes_to_dataframe`, :func:`export_catalog_csv`, and
  :func:`export_raman_shortlist`: Canonical CSV and strictly finite JSON exporters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from skimage.measure import label as connected_components
from skimage.measure import regionprops

from graphene_pipeline.preprocessing import estimate_substrate_background

__all__ = [
    "DEFAULT_CLASS_NAMES",
    "AnalysisConfig",
    "FlakeRecord",
    "classify_substrate_regime",
    "compute_cleanliness_metrics",
    "compute_flake_scores",
    "extract_flakes_from_prediction",
    "rank_raman_candidates",
    "flakes_to_dataframe",
    "export_catalog_csv",
    "export_raman_shortlist",
]

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "1L_monolayer",
    2: "2L_bilayer",
    3: "3L_trilayer",
    4: "4L_quadlayer",
}

_MIN_ERODED_PIXELS = 16
_CLEAN_RAMAN_ONLY_THRESHOLD = 0.70
_RESIDUE_FLAG_THRESHOLD = 0.15
_BLUE_TEAL_G_MINUS_R_THRESHOLD = 15.0

_RANKING_WEIGHT_KEY_MAP: dict[str, str] = {
    "confidence": "weight_confidence",
    "cleanliness": "weight_cleanliness",
    "area": "weight_area",
    "shape": "weight_shape",
}


# ---------------------------------------------------------------------------
# Validation & Serialization Helpers
# ---------------------------------------------------------------------------


def _validate_int(value: Any, name: str, *, min_value: int = 1) -> int:
    """Validate a non-boolean integer satisfying ``>= min_value``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}.")
    return int_val


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Validate a finite non-boolean real number within optional bounds."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    fval = float(value)
    if min_value is not None:
        if (min_inclusive and fval < min_value) or (not min_inclusive and fval <= min_value):
            op = ">=" if min_inclusive else ">"
            raise ValueError(f"{name} must be {op} {min_value}, got {fval}.")
    if max_value is not None:
        if (max_inclusive and fval > max_value) or (not max_inclusive and fval >= max_value):
            op = "<=" if max_inclusive else "<"
            raise ValueError(f"{name} must be {op} {max_value}, got {fval}.")
    return fval


def _validate_bool(value: Any, name: str) -> bool:
    """Validate an explicit boolean flag (Python ``bool`` or ``np.bool_``)."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {value!r}.")
    return bool(value)


def _validate_nonempty_str(value: Any, name: str) -> str:
    """Validate a non-empty string identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _resolve_class_names(
    num_classes: int,
    class_names: Mapping[Any, Any] | None,
) -> dict[int, str]:
    """Normalize and complete a ``{class_id: name}`` mapping for ``0..num_classes-1``."""
    defaults: dict[int, str] = {
        0: "background",
        **{
            cid: DEFAULT_CLASS_NAMES.get(cid, f"class_{cid}")
            for cid in range(1, num_classes)
        },
    }
    if class_names is None:
        return defaults
    if not isinstance(class_names, Mapping):
        raise ValueError(
            f"class_names must be a mapping, got {type(class_names).__name__}."
        )

    resolved = dict(defaults)
    for raw_key, name in class_names.items():
        if isinstance(raw_key, (bool, np.bool_)):
            raise ValueError(f"Invalid class_names key {raw_key!r}: expected int.")
        try:
            cid = int(raw_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid class_names key {raw_key!r}: expected int."
            ) from exc
        if 0 <= cid < num_classes:
            resolved[cid] = str(name)
    return resolved


def _validate_target_layers(
    target_layers: Any,
    num_classes: int,
    name: str = "target_layers",
) -> tuple[int, ...]:
    """Validate a non-empty sequence of foreground layer IDs in ``[1, num_classes - 1]``."""
    if isinstance(target_layers, (str, bytes)) or not isinstance(target_layers, Sequence):
        raise ValueError(
            f"{name} must be a non-empty sequence of foreground class IDs, "
            f"got {target_layers!r}."
        )
    if len(target_layers) == 0:
        raise ValueError(f"{name} must be non-empty.")

    validated: list[int] = []
    for idx, raw_cid in enumerate(target_layers):
        cid = _validate_int(raw_cid, f"{name}[{idx}]", min_value=1)
        if cid >= num_classes:
            raise ValueError(
                f"{name}[{idx}] must satisfy 1 <= c < num_classes ({num_classes}), "
                f"got {cid}."
            )
        if cid not in validated:
            validated.append(cid)
    return tuple(validated)


def _validate_rgb_array(array: np.ndarray, name: str) -> np.ndarray:
    """Validate a non-empty finite 3-channel ``(H, W, 3)`` real numeric array."""
    arr = np.asarray(array)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"{name} must have shape (H, W, 3), got shape {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"{name} spatial dimensions must be non-empty, got shape {arr.shape}."
        )
    if arr.dtype == bool or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f"{name} must have a real numeric dtype, got dtype {arr.dtype}."
        )
    arr_f = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr_f).all():
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return arr_f


def _validate_pred_mask(
    pred_mask: np.ndarray,
    spatial_shape: tuple[int, int],
    num_classes: int,
) -> np.ndarray:
    """Validate a 2D integer segmentation mask matching ``spatial_shape``."""
    mask = np.asarray(pred_mask)
    if mask.ndim != 2:
        raise ValueError(
            f"pred_mask must be a 2D array of shape (H, W), got shape {mask.shape}."
        )
    if mask.shape != spatial_shape:
        raise ValueError(
            f"pred_mask shape {mask.shape} does not match image spatial shape "
            f"{spatial_shape}."
        )
    if mask.dtype == bool or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(
            f"pred_mask must have an integer dtype, got dtype {mask.dtype}."
        )
    min_lbl = int(mask.min())
    max_lbl = int(mask.max())
    if min_lbl < 0 or max_lbl >= num_classes:
        raise ValueError(
            f"pred_mask labels must lie in [0, {num_classes - 1}], "
            f"got range [{min_lbl}, {max_lbl}]."
        )
    return mask


def _validate_prob_map(
    prob_map: np.ndarray,
    num_classes: int,
    spatial_shape: tuple[int, int],
) -> np.ndarray:
    """Validate a finite class probability map of shape ``(num_classes, H, W)``."""
    probs = np.asarray(prob_map)
    expected = (num_classes, spatial_shape[0], spatial_shape[1])
    if probs.shape != expected:
        raise ValueError(
            f"prob_map shape mismatch: expected {expected}, got {probs.shape}."
        )
    if probs.dtype == bool or not (
        np.issubdtype(probs.dtype, np.floating) or np.issubdtype(probs.dtype, np.integer)
    ):
        raise ValueError(
            f"prob_map must have a real numeric dtype, got dtype {probs.dtype}."
        )
    probs_f = probs.astype(np.float32, copy=False)
    if not np.isfinite(probs_f).all():
        raise ValueError("prob_map must contain only finite values (no NaN or Inf).")
    return probs_f


def _sanitize_json_value(value: Any, *, path: str = "metadata") -> Any:
    """Recursively convert values into strictly finite, JSON-serializable Python types."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float {fval!r} encountered at {path}.")
        return fval
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (AnalysisConfig, FlakeRecord)):
        return _sanitize_json_value(value.to_dict(), path=path)
    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist(), path=path)
    if isinstance(value, Mapping):
        return {
            str(k): _sanitize_json_value(v, path=f"{path}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [
            _sanitize_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise TypeError(
        f"Unsupported value of type {type(value).__name__} at {path} for JSON export."
    )


# ---------------------------------------------------------------------------
# Configuration & Data Records
# ---------------------------------------------------------------------------


@dataclass
class AnalysisConfig:
    """Configuration for flake characterization, cleanliness scoring, and Raman ranking."""

    pixel_size_um: float = 0.387
    num_classes: int = 5
    class_names: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))
    min_area_px: int = 200
    min_flake_area_um2: float = 50.0
    top_k_raman_candidates: int = 10
    target_layers: tuple[int, ...] = (1,)
    min_confidence: float = 0.65
    exclude_border_flakes: bool = True
    cleanliness_erosion_px: int = 2
    cleanliness_sigma_ref: float = 0.035
    cleanliness_outlier_tol: float = 0.055
    target_area_um2: float = 400.0
    weight_confidence: float = 0.30
    weight_cleanliness: float = 0.30
    weight_area: float = 0.25
    weight_shape: float = 0.15

    def __post_init__(self) -> None:
        self.pixel_size_um = _validate_float(
            self.pixel_size_um,
            "pixel_size_um",
            min_value=0.0,
            min_inclusive=False,
        )
        self.num_classes = _validate_int(self.num_classes, "num_classes", min_value=2)
        self.class_names = _resolve_class_names(self.num_classes, self.class_names)
        self.min_area_px = _validate_int(self.min_area_px, "min_area_px", min_value=1)
        self.min_flake_area_um2 = _validate_float(
            self.min_flake_area_um2,
            "min_flake_area_um2",
            min_value=0.0,
            min_inclusive=False,
        )
        self.top_k_raman_candidates = _validate_int(
            self.top_k_raman_candidates,
            "top_k_raman_candidates",
            min_value=1,
        )
        self.target_layers = _validate_target_layers(
            self.target_layers,
            self.num_classes,
            name="target_layers",
        )
        self.min_confidence = _validate_float(
            self.min_confidence,
            "min_confidence",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=True,
        )
        self.exclude_border_flakes = _validate_bool(
            self.exclude_border_flakes,
            "exclude_border_flakes",
        )
        self.cleanliness_erosion_px = _validate_int(
            self.cleanliness_erosion_px,
            "cleanliness_erosion_px",
            min_value=0,
        )
        self.cleanliness_sigma_ref = _validate_float(
            self.cleanliness_sigma_ref,
            "cleanliness_sigma_ref",
            min_value=0.0,
            min_inclusive=False,
        )
        self.cleanliness_outlier_tol = _validate_float(
            self.cleanliness_outlier_tol,
            "cleanliness_outlier_tol",
            min_value=0.0,
            min_inclusive=False,
        )
        self.target_area_um2 = _validate_float(
            self.target_area_um2,
            "target_area_um2",
            min_value=0.0,
            min_inclusive=False,
        )

        self.weight_confidence = _validate_float(
            self.weight_confidence,
            "weight_confidence",
            min_value=0.0,
            min_inclusive=True,
        )
        self.weight_cleanliness = _validate_float(
            self.weight_cleanliness,
            "weight_cleanliness",
            min_value=0.0,
            min_inclusive=True,
        )
        self.weight_area = _validate_float(
            self.weight_area,
            "weight_area",
            min_value=0.0,
            min_inclusive=True,
        )
        self.weight_shape = _validate_float(
            self.weight_shape,
            "weight_shape",
            min_value=0.0,
            min_inclusive=True,
        )

        weight_sum = (
            self.weight_confidence
            + self.weight_cleanliness
            + self.weight_area
            + self.weight_shape
        )
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError(
                "Ranking weights (weight_confidence, weight_cleanliness, weight_area, "
                f"weight_shape) must have a finite positive sum, got {weight_sum!r}."
            )

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> AnalysisConfig:
        """Build an :class:`AnalysisConfig` from a full YAML config dict or flat dict.

        Supports reading nested keys from ``cfg["data"]`` (``pixel_size_um``,
        ``classes``), ``cfg["model"]`` (``num_classes``), and ``cfg["analysis"]``
        (including nested ``ranking_weights``), as well as flat dictionaries with
        direct field names or ``ranking_weights`` / ``classes`` aliases.
        """
        if not isinstance(cfg, Mapping):
            raise ValueError(f"cfg must be a mapping, got {type(cfg).__name__}.")

        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}

        def _apply_ranking_weights(raw_weights: Any) -> None:
            if not isinstance(raw_weights, Mapping):
                raise ValueError(
                    "ranking_weights must be a mapping, "
                    f"got {type(raw_weights).__name__}."
                )
            for short_key, attr_name in _RANKING_WEIGHT_KEY_MAP.items():
                if short_key in raw_weights:
                    kwargs[attr_name] = raw_weights[short_key]

        is_nested = any(
            section in cfg and isinstance(cfg[section], Mapping)
            for section in ("analysis", "data", "model")
        )

        if is_nested:
            data_cfg = cfg.get("data")
            if isinstance(data_cfg, Mapping):
                if "pixel_size_um" in data_cfg:
                    kwargs["pixel_size_um"] = data_cfg["pixel_size_um"]
                if "classes" in data_cfg:
                    kwargs["class_names"] = data_cfg["classes"]

            model_cfg = cfg.get("model")
            if isinstance(model_cfg, Mapping) and "num_classes" in model_cfg:
                kwargs["num_classes"] = model_cfg["num_classes"]

            analysis_cfg = cfg.get("analysis")
            if isinstance(analysis_cfg, Mapping):
                if "ranking_weights" in analysis_cfg:
                    _apply_ranking_weights(analysis_cfg["ranking_weights"])
                if "classes" in analysis_cfg and "class_names" not in analysis_cfg:
                    kwargs["class_names"] = analysis_cfg["classes"]
                for key, val in analysis_cfg.items():
                    if key in valid_names:
                        kwargs[key] = val
        else:
            if "ranking_weights" in cfg:
                _apply_ranking_weights(cfg["ranking_weights"])
            if "classes" in cfg and "class_names" not in cfg:
                kwargs["class_names"] = cfg["classes"]
            for key, val in cfg.items():
                if key in valid_names:
                    kwargs[key] = val

        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe Python dictionary."""
        return {
            "pixel_size_um": float(self.pixel_size_um),
            "num_classes": int(self.num_classes),
            "class_names": {str(k): str(v) for k, v in self.class_names.items()},
            "min_area_px": int(self.min_area_px),
            "min_flake_area_um2": float(self.min_flake_area_um2),
            "top_k_raman_candidates": int(self.top_k_raman_candidates),
            "target_layers": [int(c) for c in self.target_layers],
            "min_confidence": float(self.min_confidence),
            "exclude_border_flakes": bool(self.exclude_border_flakes),
            "cleanliness_erosion_px": int(self.cleanliness_erosion_px),
            "cleanliness_sigma_ref": float(self.cleanliness_sigma_ref),
            "cleanliness_outlier_tol": float(self.cleanliness_outlier_tol),
            "target_area_um2": float(self.target_area_um2),
            "weight_confidence": float(self.weight_confidence),
            "weight_cleanliness": float(self.weight_cleanliness),
            "weight_area": float(self.weight_area),
            "weight_shape": float(self.weight_shape),
        }


@dataclass
class FlakeRecord:
    """Flat, lab-ready physical characterization record for a single detected flake."""

    flake_id: str
    image_id: str
    model_name: str
    class_id: int
    layer_label: str
    area_px: int
    area_um2: float
    major_axis_um: float
    minor_axis_um: float
    aspect_ratio: float
    solidity: float
    extent: float
    circularity: float
    centroid_x_px: float
    centroid_y_px: float
    bbox_r0: int
    bbox_c0: int
    bbox_r1: int
    bbox_c1: int
    touches_border: bool
    contrast_r: float
    contrast_g: float
    contrast_b: float
    contrast_r_std: float
    contrast_g_std: float
    contrast_b_std: float
    bg_r: float
    bg_g: float
    bg_b: float
    substrate_regime: str
    confidence: float
    predictive_entropy: float | None
    interior_contrast_std: float
    residue_pixel_frac: float
    cleanliness_score: float
    shape_score: float
    area_score: float
    raman_priority_score: float
    recommended_check: str
    verification_reason: str
    rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a strictly finite, JSON-serializable native Python dict."""
        return {
            "flake_id": str(self.flake_id),
            "image_id": str(self.image_id),
            "model_name": str(self.model_name),
            "class_id": _validate_int(self.class_id, "class_id", min_value=0),
            "layer_label": str(self.layer_label),
            "area_px": _validate_int(self.area_px, "area_px", min_value=0),
            "area_um2": _validate_float(self.area_um2, "area_um2"),
            "major_axis_um": _validate_float(self.major_axis_um, "major_axis_um"),
            "minor_axis_um": _validate_float(self.minor_axis_um, "minor_axis_um"),
            "aspect_ratio": _validate_float(self.aspect_ratio, "aspect_ratio"),
            "solidity": _validate_float(self.solidity, "solidity"),
            "extent": _validate_float(self.extent, "extent"),
            "circularity": _validate_float(self.circularity, "circularity"),
            "centroid_x_px": _validate_float(self.centroid_x_px, "centroid_x_px"),
            "centroid_y_px": _validate_float(self.centroid_y_px, "centroid_y_px"),
            "bbox_r0": _validate_int(self.bbox_r0, "bbox_r0", min_value=0),
            "bbox_c0": _validate_int(self.bbox_c0, "bbox_c0", min_value=0),
            "bbox_r1": _validate_int(self.bbox_r1, "bbox_r1", min_value=0),
            "bbox_c1": _validate_int(self.bbox_c1, "bbox_c1", min_value=0),
            "touches_border": bool(self.touches_border),
            "contrast_r": _validate_float(self.contrast_r, "contrast_r"),
            "contrast_g": _validate_float(self.contrast_g, "contrast_g"),
            "contrast_b": _validate_float(self.contrast_b, "contrast_b"),
            "contrast_r_std": _validate_float(self.contrast_r_std, "contrast_r_std"),
            "contrast_g_std": _validate_float(self.contrast_g_std, "contrast_g_std"),
            "contrast_b_std": _validate_float(self.contrast_b_std, "contrast_b_std"),
            "bg_r": _validate_float(self.bg_r, "bg_r"),
            "bg_g": _validate_float(self.bg_g, "bg_g"),
            "bg_b": _validate_float(self.bg_b, "bg_b"),
            "substrate_regime": str(self.substrate_regime),
            "confidence": _validate_float(self.confidence, "confidence"),
            "predictive_entropy": (
                None
                if self.predictive_entropy is None
                else _validate_float(self.predictive_entropy, "predictive_entropy")
            ),
            "interior_contrast_std": _validate_float(
                self.interior_contrast_std, "interior_contrast_std"
            ),
            "residue_pixel_frac": _validate_float(
                self.residue_pixel_frac, "residue_pixel_frac"
            ),
            "cleanliness_score": _validate_float(
                self.cleanliness_score, "cleanliness_score"
            ),
            "shape_score": _validate_float(self.shape_score, "shape_score"),
            "area_score": _validate_float(self.area_score, "area_score"),
            "raman_priority_score": _validate_float(
                self.raman_priority_score, "raman_priority_score"
            ),
            "recommended_check": str(self.recommended_check),
            "verification_reason": str(self.verification_reason),
            "rank": (
                None
                if self.rank is None
                else _validate_int(self.rank, "rank", min_value=1)
            ),
        }


_FLAKE_RECORD_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(FlakeRecord))


@dataclass(slots=True)
class _ExtractedComponent:
    """Internal normalized flake instance prior to full physical scoring."""

    class_id: int
    bbox: tuple[int, int, int, int]
    mask_crop: np.ndarray
    area_px: int
    confidence: float
    centroid_x_px: float
    centroid_y_px: float
    major_px: float
    minor_px: float
    solidity: float
    extent: float
    perimeter: float


# ---------------------------------------------------------------------------
# Physics-Informed Metrics & Scoring
# ---------------------------------------------------------------------------


def classify_substrate_regime(bg_rgb: Sequence[float] | np.ndarray) -> str:
    """Classify the SiO2/Si substrate optical regime from median background RGB.

    Matches the Step 2 bimodal substrate split: returns ``"blue_teal"`` when
    ``bg_G - bg_R >= 15.0`` and ``"violet_purple"`` otherwise.

    Args:
        bg_rgb: 3-element RGB background intensity vector ``(R, G, B)``.

    Returns:
        ``"blue_teal"`` or ``"violet_purple"``.

    Raises:
        ValueError: If ``bg_rgb`` is not a finite 3-element real numeric sequence.
    """
    if isinstance(bg_rgb, (str, bytes)):
        raise ValueError(f"bg_rgb must be a 3-element numeric sequence, got {bg_rgb!r}.")
    arr = np.asarray(bg_rgb)
    if arr.shape != (3,) or arr.dtype == bool or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f"bg_rgb must be a 3-element real numeric sequence of shape (3,), "
            f"got shape {arr.shape} and dtype {arr.dtype}."
        )
    rgb = arr.astype(np.float64, copy=False)
    if not np.isfinite(rgb).all():
        raise ValueError(f"bg_rgb must contain only finite numbers, got {bg_rgb!r}.")
    return (
        "blue_teal"
        if float(rgb[1]) - float(rgb[0]) >= _BLUE_TEAL_G_MINUS_R_THRESHOLD
        else "violet_purple"
    )


def compute_cleanliness_metrics(
    contrast_crop: np.ndarray,
    mask_crop: np.ndarray,
    *,
    erosion_px: int = 2,
    sigma_ref: float = 0.035,
    outlier_tol: float = 0.055,
) -> tuple[float, float, float]:
    """Compute physics-informed flake interior cleanliness metrics from RGB contrast.

    Erodes the flake mask inward by ``erosion_px`` pixels so diffraction-blurred
    boundaries do not penalize clean flakes; gracefully falls back to ``erosion_px=1``
    and then the un-eroded mask whenever erosion leaves fewer than 16 pixels (e.g.
    narrow ribbons). On interior pixels, combines exponential contrast uniformity and
    robust L2-from-median outlier rejection (capturing glue bubbles, adhesive residue,
    and multilayer folds).

    Args:
        contrast_crop: Cropped relative RGB optical contrast array of shape ``(H, W, 3)``.
        mask_crop: Binary/boolean flake mask of shape ``(H, W)`` with ``>= 1`` True pixel.
        erosion_px: Boundary erosion radius in pixels (``>= 0``). Defaults to ``2``.
        sigma_ref: Reference RMS contrast std scale (``> 0``) for interior uniformity.
        outlier_tol: L2 RGB contrast deviation threshold (``> 0``) flagging residue/folds.

    Returns:
        Tuple ``(cleanliness_score, interior_contrast_std, residue_pixel_frac)``,
        where ``cleanliness_score`` and ``residue_pixel_frac`` lie in ``[0, 1]`` and
        ``interior_contrast_std >= 0.0``.

    Raises:
        ValueError: If array shapes/dtypes are invalid, ``mask_crop`` is empty,
            ``contrast_crop`` has non-finite values, or parameters are out of bounds.
    """
    contrast_f32 = _validate_rgb_array(contrast_crop, "contrast_crop")
    erosion_iters = _validate_int(erosion_px, "erosion_px", min_value=0)
    sigma_val = _validate_float(
        sigma_ref, "sigma_ref", min_value=0.0, min_inclusive=False
    )
    tol_val = _validate_float(
        outlier_tol, "outlier_tol", min_value=0.0, min_inclusive=False
    )

    mask_arr = np.asarray(mask_crop)
    if mask_arr.ndim != 2:
        raise ValueError(
            f"mask_crop must be a 2D array of shape (H, W), got shape {mask_arr.shape}."
        )
    if mask_arr.shape != contrast_f32.shape[:2]:
        raise ValueError(
            f"mask_crop shape {mask_arr.shape} does not match contrast_crop spatial "
            f"shape {contrast_f32.shape[:2]}."
        )
    if not (mask_arr.dtype == bool or np.issubdtype(mask_arr.dtype, np.integer)):
        raise ValueError(
            f"mask_crop must have a boolean or integer dtype, got dtype {mask_arr.dtype}."
        )

    mask_bool = mask_arr.astype(bool, copy=False)
    if not np.any(mask_bool):
        raise ValueError("mask_crop must contain at least one True pixel.")

    interior_mask = mask_bool
    if erosion_iters > 0:
        eroded = binary_erosion(mask_bool, iterations=erosion_iters, border_value=0)
        if int(np.count_nonzero(eroded)) >= _MIN_ERODED_PIXELS:
            interior_mask = eroded
        elif erosion_iters > 1:
            eroded_one = binary_erosion(mask_bool, iterations=1, border_value=0)
            if int(np.count_nonzero(eroded_one)) >= _MIN_ERODED_PIXELS:
                interior_mask = eroded_one

    pixels = np.asarray(contrast_f32[interior_mask], dtype=np.float64)
    per_ch_std = np.std(pixels, axis=0)
    interior_contrast_std = float(np.sqrt(np.mean(per_ch_std * per_ch_std)))
    interior_uniformity = float(np.exp(-interior_contrast_std / sigma_val))

    med = np.median(pixels, axis=0)
    dists = np.linalg.norm(pixels - med, axis=1)
    residue_pixel_frac = float(np.mean(dists > tol_val))

    cleanliness_score = float(
        np.clip(
            0.60 * interior_uniformity + 0.40 * (1.0 - residue_pixel_frac),
            0.0,
            1.0,
        )
    )
    return cleanliness_score, interior_contrast_std, residue_pixel_frac


def compute_flake_scores(
    *,
    area_um2: float,
    solidity: float,
    aspect_ratio: float,
    confidence: float,
    cleanliness_score: float,
    config: AnalysisConfig,
) -> tuple[float, float, float]:
    """Compute bounded ``[0, 1]`` area, shape, and composite Raman priority scores.

    Args:
        area_um2: Calibrated flake area in square micrometers.
        solidity: Flake solidity (area / convex hull area) in ``[0, 1]``.
        aspect_ratio: Ratio of major to minor principal axis length (``>= 1``).
        confidence: Model detection confidence in ``[0, 1]``.
        cleanliness_score: Interior cleanliness score in ``[0, 1]``.
        config: Validated :class:`AnalysisConfig` providing area scales and weights.

    Returns:
        Tuple ``(area_score, shape_score, raman_priority_score)``, all strictly
        finite floats bounded in ``[0.0, 1.0]``.
    """
    if not isinstance(config, AnalysisConfig):
        raise TypeError(
            f"config must be an AnalysisConfig instance, got {type(config).__name__}."
        )

    area_val = _validate_float(area_um2, "area_um2")
    sol_val = _validate_float(solidity, "solidity")
    ar_val = _validate_float(aspect_ratio, "aspect_ratio")
    conf_val = _validate_float(confidence, "confidence")
    clean_val = _validate_float(cleanliness_score, "cleanliness_score")

    if area_val <= 0.0:
        area_score = 0.0
    else:
        denom = math.log1p(config.target_area_um2 / config.min_flake_area_um2)
        raw_area = math.log1p(area_val / config.min_flake_area_um2) / denom
        area_score = float(np.clip(raw_area, 0.0, 1.0))

    sol_clipped = float(np.clip(sol_val, 0.0, 1.0))
    elongation_term = min(1.0, 2.0 / max(ar_val, 1.0))
    shape_score = float(
        np.clip(0.65 * sol_clipped + 0.35 * elongation_term, 0.0, 1.0)
    )

    conf_clipped = float(np.clip(conf_val, 0.0, 1.0))
    clean_clipped = float(np.clip(clean_val, 0.0, 1.0))

    w_sum = (
        config.weight_confidence
        + config.weight_cleanliness
        + config.weight_area
        + config.weight_shape
    )
    w_conf = config.weight_confidence / w_sum
    w_clean = config.weight_cleanliness / w_sum
    w_area = config.weight_area / w_sum
    w_shape = config.weight_shape / w_sum

    raman_priority_score = float(
        np.clip(
            w_conf * conf_clipped
            + w_clean * clean_clipped
            + w_area * area_score
            + w_shape * shape_score,
            0.0,
            1.0,
        )
    )
    return area_score, shape_score, raman_priority_score


# ---------------------------------------------------------------------------
# Internal Extraction & Recommendation Helpers
# ---------------------------------------------------------------------------


def _compute_predictive_entropy(
    prob_map: np.ndarray,
    bbox: tuple[int, int, int, int],
    mask_crop: np.ndarray,
    num_classes: int,
) -> float:
    """Compute mean normalized Shannon entropy in ``[0, 1]`` over flake pixels."""
    r0, c0, r1, c1 = bbox
    p_pix = np.asarray(prob_map[:, r0:r1, c0:c1][:, mask_crop], dtype=np.float64)
    p_pix = np.clip(p_pix, 0.0, 1.0)
    p_sum = p_pix.sum(axis=0, keepdims=True)
    p_norm = np.where(p_sum > 0.0, p_pix / np.maximum(p_sum, 1e-12), 1.0 / num_classes)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p_norm > 0.0, np.log(p_norm), 0.0)
    pixel_entropy = -np.sum(p_norm * log_p, axis=0)
    norm_entropy = pixel_entropy / math.log(num_classes)
    return float(np.clip(np.mean(norm_entropy), 0.0, 1.0))


def _extract_components_from_instances(
    pred_instances: Sequence[Mapping[str, Any]],
    *,
    spatial_shape: tuple[int, int],
    cfg: AnalysisConfig,
    prob_map: np.ndarray | None,
) -> list[_ExtractedComponent]:
    """Parse explicit model instance dicts (e.g. Contrast-GMM) into components."""
    if isinstance(pred_instances, (str, bytes)) or not isinstance(
        pred_instances, Sequence
    ):
        raise ValueError(
            "pred_instances must be a sequence of instance mappings, "
            f"got {type(pred_instances).__name__}."
        )

    height, width = spatial_shape
    components: list[_ExtractedComponent] = []

    for idx, raw in enumerate(pred_instances):
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"pred_instances[{idx}] must be a mapping, got {type(raw).__name__}."
            )
        if "class_id" not in raw:
            raise ValueError(
                f"pred_instances[{idx}] is missing required key 'class_id'."
            )

        cid = _validate_int(
            raw["class_id"], f"pred_instances[{idx}]['class_id']", min_value=0
        )
        if not (1 <= cid < cfg.num_classes):
            continue

        if "bbox" in raw and ("mask_crop" in raw or "binary_mask" in raw):
            bbox_raw = raw["bbox"]
            if isinstance(bbox_raw, (str, bytes)) or not isinstance(bbox_raw, Sequence):
                raise ValueError(
                    f"pred_instances[{idx}]['bbox'] must be a 4-element sequence, "
                    f"got {bbox_raw!r}."
                )
            if len(bbox_raw) != 4:
                raise ValueError(
                    f"pred_instances[{idx}]['bbox'] must have 4 elements "
                    f"(min_row, min_col, max_row, max_col), got {bbox_raw!r}."
                )
            min_r, min_c, max_r, max_c = (
                _validate_int(v, f"pred_instances[{idx}]['bbox']", min_value=0)
                for v in bbox_raw
            )
            if not (0 <= min_r < max_r <= height and 0 <= min_c < max_c <= width):
                raise ValueError(
                    f"pred_instances[{idx}]['bbox']={bbox_raw!r} is out of bounds "
                    f"for image shape {(height, width)}."
                )
            crop_key = "mask_crop" if "mask_crop" in raw else "binary_mask"
            crop_arr = np.asarray(raw[crop_key])
            expected_crop = (max_r - min_r, max_c - min_c)
            if crop_arr.shape != expected_crop:
                raise ValueError(
                    f"pred_instances[{idx}]['{crop_key}'] shape {crop_arr.shape} "
                    f"does not match bbox shape {expected_crop}."
                )
            if not (
                crop_arr.dtype == bool or np.issubdtype(crop_arr.dtype, np.integer)
            ):
                raise ValueError(
                    f"pred_instances[{idx}]['{crop_key}'] must have a boolean or "
                    f"integer dtype, got {crop_arr.dtype}."
                )
            raw_crop_bool = crop_arr.astype(bool, copy=False)
            rows = np.flatnonzero(raw_crop_bool.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(raw_crop_bool.any(axis=0))
            sr0, sr1 = int(rows[0]), int(rows[-1]) + 1
            sc0, sc1 = int(cols[0]), int(cols[-1]) + 1
            abs_r0, abs_r1 = min_r + sr0, min_r + sr1
            abs_c0, abs_c1 = min_c + sc0, min_c + sc1
            mask_crop = np.ascontiguousarray(raw_crop_bool[sr0:sr1, sc0:sc1])
        elif "mask" in raw:
            full_arr = np.asarray(raw["mask"])
            if full_arr.shape != spatial_shape:
                raise ValueError(
                    f"pred_instances[{idx}]['mask'] shape {full_arr.shape} "
                    f"does not match image shape {spatial_shape}."
                )
            if not (
                full_arr.dtype == bool or np.issubdtype(full_arr.dtype, np.integer)
            ):
                raise ValueError(
                    f"pred_instances[{idx}]['mask'] must have a boolean or integer "
                    f"dtype, got {full_arr.dtype}."
                )
            full_mask = full_arr.astype(bool, copy=False)
            rows = np.flatnonzero(full_mask.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(full_mask.any(axis=0))
            abs_r0, abs_r1 = int(rows[0]), int(rows[-1]) + 1
            abs_c0, abs_c1 = int(cols[0]), int(cols[-1]) + 1
            mask_crop = np.ascontiguousarray(full_mask[abs_r0:abs_r1, abs_c0:abs_c1])
        else:
            raise ValueError(
                f"pred_instances[{idx}] must provide either ('bbox' and 'mask_crop'/"
                f"'binary_mask') or 'mask'."
            )

        area_px = int(np.count_nonzero(mask_crop))
        if area_px < cfg.min_area_px:
            continue

        if "confidence" in raw and raw["confidence"] is not None:
            conf = float(
                np.clip(
                    _validate_float(
                        raw["confidence"], f"pred_instances[{idx}]['confidence']"
                    ),
                    0.0,
                    1.0,
                )
            )
        elif prob_map is not None:
            conf = float(
                np.clip(
                    np.mean(prob_map[cid, abs_r0:abs_r1, abs_c0:abs_c1][mask_crop]),
                    0.0,
                    1.0,
                )
            )
        else:
            conf = 1.0

        prop = regionprops(mask_crop.astype(np.uint8))[0]
        cy_local, cx_local = prop.centroid
        components.append(
            _ExtractedComponent(
                class_id=cid,
                bbox=(abs_r0, abs_c0, abs_r1, abs_c1),
                mask_crop=mask_crop,
                area_px=area_px,
                confidence=conf,
                centroid_x_px=float(abs_c0 + cx_local),
                centroid_y_px=float(abs_r0 + cy_local),
                major_px=float(prop.axis_major_length),
                minor_px=float(prop.axis_minor_length),
                solidity=float(np.clip(prop.solidity, 0.0, 1.0)),
                extent=float(np.clip(prop.extent, 0.0, 1.0)),
                perimeter=float(prop.perimeter),
            )
        )

    return components


def _extract_components_from_mask(
    pred_mask: np.ndarray,
    *,
    cfg: AnalysisConfig,
    prob_map: np.ndarray | None,
) -> list[_ExtractedComponent]:
    """Extract per-class 8-connected components ``>= min_area_px`` from a semantic mask."""
    fg_mask = pred_mask > 0
    fg_rows = np.flatnonzero(fg_mask.any(axis=1))
    if fg_rows.size == 0:
        return []

    fg_r0, fg_r1 = int(fg_rows[0]), int(fg_rows[-1]) + 1
    fg_cols = np.flatnonzero(fg_mask[fg_r0:fg_r1].any(axis=0))
    fg_c0, fg_c1 = int(fg_cols[0]), int(fg_cols[-1]) + 1

    fg_crop = pred_mask[fg_r0:fg_r1, fg_c0:fg_c1]
    class_counts = np.bincount(fg_crop.ravel(), minlength=cfg.num_classes)
    components: list[_ExtractedComponent] = []

    for cid in range(1, cfg.num_classes):
        if int(class_counts[cid]) < cfg.min_area_px:
            continue

        class_bin = fg_crop == cid
        c_rows = np.flatnonzero(class_bin.any(axis=1))
        cr0, cr1 = int(c_rows[0]), int(c_rows[-1]) + 1
        c_cols = np.flatnonzero(class_bin[cr0:cr1].any(axis=0))
        cc0, cc1 = int(c_cols[0]), int(c_cols[-1]) + 1

        off_r = fg_r0 + cr0
        off_c = fg_c0 + cc0
        labeled = connected_components(class_bin[cr0:cr1, cc0:cc1], connectivity=2)

        for prop in regionprops(labeled):
            area_px = int(prop.area)
            if area_px < cfg.min_area_px:
                continue

            min_r, min_c, max_r, max_c = (int(v) for v in prop.bbox)
            abs_r0, abs_c0 = min_r + off_r, min_c + off_c
            abs_r1, abs_c1 = max_r + off_r, max_c + off_c
            mask_crop = np.ascontiguousarray(np.asarray(prop.image, dtype=bool))

            if prob_map is not None:
                conf = float(
                    np.clip(
                        np.mean(prob_map[cid, abs_r0:abs_r1, abs_c0:abs_c1][mask_crop]),
                        0.0,
                        1.0,
                    )
                )
            else:
                conf = 1.0

            cy_local, cx_local = prop.centroid
            components.append(
                _ExtractedComponent(
                    class_id=cid,
                    bbox=(abs_r0, abs_c0, abs_r1, abs_c1),
                    mask_crop=mask_crop,
                    area_px=area_px,
                    confidence=conf,
                    centroid_x_px=float(off_c + cx_local),
                    centroid_y_px=float(off_r + cy_local),
                    major_px=float(prop.axis_major_length),
                    minor_px=float(prop.axis_minor_length),
                    solidity=float(np.clip(prop.solidity, 0.0, 1.0)),
                    extent=float(np.clip(prop.extent, 0.0, 1.0)),
                    perimeter=float(prop.perimeter),
                )
            )

    return components


def _recommend_verification(
    *,
    class_id: int,
    layer_label: str,
    area_um2: float,
    confidence: float,
    cleanliness_score: float,
    solidity: float,
    residue_pixel_frac: float,
    touches_border: bool,
) -> tuple[str, str]:
    """Generate physics-informed verification modality and concise factual summary."""
    if class_id in (1, 2) and cleanliness_score >= _CLEAN_RAMAN_ONLY_THRESHOLD:
        recommended_check = "Raman (2D/G ratio)"
    else:
        recommended_check = "Raman + AFM"

    short_layer = layer_label.split("_", 1)[0] if "_" in layer_label else layer_label
    if cleanliness_score >= _CLEAN_RAMAN_ONLY_THRESHOLD:
        prefix = "Border-clipped" if touches_border else "Clean"
    elif residue_pixel_frac >= _RESIDUE_FLAG_THRESHOLD:
        prefix = "Residue-flagged"
    else:
        prefix = "Moderate-variance"

    verification_reason = (
        f"{prefix} {short_layer} ({area_um2:.0f} um^2, "
        f"conf {confidence:.2f}, clean {cleanliness_score:.2f}, sol {solidity:.2f})"
    )
    return recommended_check, verification_reason


# ---------------------------------------------------------------------------
# Public Flake Extraction, Ranking & Export API
# ---------------------------------------------------------------------------


def extract_flakes_from_prediction(
    image_rgb: np.ndarray,
    contrast_hwc: np.ndarray,
    pred_mask: np.ndarray,
    *,
    image_id: str,
    model_name: str,
    config: AnalysisConfig | None = None,
    prob_map: np.ndarray | None = None,
    pred_instances: Sequence[Mapping[str, Any]] | None = None,
) -> list[FlakeRecord]:
    """Extract characterized :class:`FlakeRecord` entries from model predictions.

    Supports both deep-learning semantic outputs (PyTorch U-Net ``pred_mask`` +
    ``prob_map``) and instance-level physics outputs (Contrast-GMM
    ``pred_instances``). Returned records are deterministically ordered by
    ``(class_id, -area_px, bbox_r0, bbox_c0)``.

    Args:
        image_rgb: RGB microscopy image of shape ``(H, W, 3)``.
        contrast_hwc: Relative RGB optical contrast map of shape ``(H, W, 3)``.
        pred_mask: Predicted integer semantic segmentation mask of shape ``(H, W)``.
        image_id: Non-empty frame identifier used as prefix in ``flake_id``.
        model_name: Non-empty model identifier (e.g. ``"unet"``, ``"contrast_gmm"``).
        config: Optional :class:`AnalysisConfig`; defaults to :class:`AnalysisConfig()`.
        prob_map: Optional per-class probability map of shape ``(num_classes, H, W)``.
            When provided, enables pixel-averaged ``predictive_entropy`` computation
            and per-component confidence estimation (when ``pred_instances`` is None).
        pred_instances: Optional explicit list of instance dicts (e.g. Contrast-GMM
            outputs with ``class_id``, ``confidence``, and ``bbox`` + ``mask_crop`` /
            ``binary_mask`` or full ``mask``).

    Returns:
        Deterministically ordered list of characterized :class:`FlakeRecord` objects.

    Raises:
        ValueError: If array shapes, dtypes, labels, or configuration inputs are invalid.
    """
    cfg = config if config is not None else AnalysisConfig()
    if not isinstance(cfg, AnalysisConfig):
        raise TypeError(
            f"config must be an AnalysisConfig instance or None, "
            f"got {type(cfg).__name__}."
        )

    img_id = _validate_nonempty_str(image_id, "image_id")
    mdl_name = _validate_nonempty_str(model_name, "model_name")

    img_f32 = _validate_rgb_array(image_rgb, "image_rgb")
    contrast_f32 = _validate_rgb_array(contrast_hwc, "contrast_hwc")
    if contrast_f32.shape != img_f32.shape:
        raise ValueError(
            f"contrast_hwc shape {contrast_f32.shape} does not match image_rgb shape "
            f"{img_f32.shape}."
        )

    height, width = int(img_f32.shape[0]), int(img_f32.shape[1])
    mask_arr = _validate_pred_mask(pred_mask, (height, width), cfg.num_classes)
    probs_f32 = (
        _validate_prob_map(prob_map, cfg.num_classes, (height, width))
        if prob_map is not None
        else None
    )

    bg_rgb = estimate_substrate_background(img_f32)
    bg_r, bg_g, bg_b = float(bg_rgb[0]), float(bg_rgb[1]), float(bg_rgb[2])
    substrate_regime = classify_substrate_regime(bg_rgb)

    if pred_instances is not None:
        components = _extract_components_from_instances(
            pred_instances,
            spatial_shape=(height, width),
            cfg=cfg,
            prob_map=probs_f32,
        )
    else:
        components = _extract_components_from_mask(
            mask_arr,
            cfg=cfg,
            prob_map=probs_f32,
        )

    if not components:
        return []

    components.sort(
        key=lambda c: (
            c.class_id,
            -c.area_px,
            c.bbox[0],
            c.bbox[1],
            c.bbox[2],
            c.bbox[3],
        )
    )

    px_um = cfg.pixel_size_um
    px_area_um2 = px_um * px_um
    per_class_counter: dict[int, int] = {}
    records: list[FlakeRecord] = []

    for comp in components:
        cid = comp.class_id
        inst_idx = per_class_counter.get(cid, 0) + 1
        per_class_counter[cid] = inst_idx

        flake_id = f"{img_id}_c{cid}_{inst_idx:03d}"
        layer_label = cfg.class_names.get(cid, f"class_{cid}")

        r0, c0, r1, c1 = comp.bbox
        area_um2 = float(comp.area_px * px_area_um2)
        major_axis_um = float(comp.major_px * px_um)
        minor_axis_um = float(comp.minor_px * px_um)
        aspect_ratio = float(max(1.0, comp.major_px / max(comp.minor_px, 1.0)))
        circularity = float(
            np.clip(
                (4.0 * math.pi * float(comp.area_px))
                / max(comp.perimeter * comp.perimeter, 1e-6),
                0.0,
                1.0,
            )
        )
        touches_border = bool(r0 == 0 or c0 == 0 or r1 == height or c1 == width)

        contrast_crop = contrast_f32[r0:r1, c0:c1]
        flake_contrast = np.asarray(contrast_crop[comp.mask_crop], dtype=np.float64)
        c_mean = np.mean(flake_contrast, axis=0)
        c_std = np.std(flake_contrast, axis=0)

        cleanliness_score, interior_contrast_std, residue_pixel_frac = (
            compute_cleanliness_metrics(
                contrast_crop,
                comp.mask_crop,
                erosion_px=cfg.cleanliness_erosion_px,
                sigma_ref=cfg.cleanliness_sigma_ref,
                outlier_tol=cfg.cleanliness_outlier_tol,
            )
        )
        area_score, shape_score, raman_priority_score = compute_flake_scores(
            area_um2=area_um2,
            solidity=comp.solidity,
            aspect_ratio=aspect_ratio,
            confidence=comp.confidence,
            cleanliness_score=cleanliness_score,
            config=cfg,
        )

        predictive_entropy = (
            _compute_predictive_entropy(
                probs_f32, comp.bbox, comp.mask_crop, cfg.num_classes
            )
            if probs_f32 is not None
            else None
        )

        recommended_check, verification_reason = _recommend_verification(
            class_id=cid,
            layer_label=layer_label,
            area_um2=area_um2,
            confidence=comp.confidence,
            cleanliness_score=cleanliness_score,
            solidity=comp.solidity,
            residue_pixel_frac=residue_pixel_frac,
            touches_border=touches_border,
        )

        records.append(
            FlakeRecord(
                flake_id=flake_id,
                image_id=img_id,
                model_name=mdl_name,
                class_id=cid,
                layer_label=layer_label,
                area_px=comp.area_px,
                area_um2=area_um2,
                major_axis_um=major_axis_um,
                minor_axis_um=minor_axis_um,
                aspect_ratio=aspect_ratio,
                solidity=comp.solidity,
                extent=comp.extent,
                circularity=circularity,
                centroid_x_px=comp.centroid_x_px,
                centroid_y_px=comp.centroid_y_px,
                bbox_r0=r0,
                bbox_c0=c0,
                bbox_r1=r1,
                bbox_c1=c1,
                touches_border=touches_border,
                contrast_r=float(c_mean[0]),
                contrast_g=float(c_mean[1]),
                contrast_b=float(c_mean[2]),
                contrast_r_std=float(c_std[0]),
                contrast_g_std=float(c_std[1]),
                contrast_b_std=float(c_std[2]),
                bg_r=bg_r,
                bg_g=bg_g,
                bg_b=bg_b,
                substrate_regime=substrate_regime,
                confidence=comp.confidence,
                predictive_entropy=predictive_entropy,
                interior_contrast_std=interior_contrast_std,
                residue_pixel_frac=residue_pixel_frac,
                cleanliness_score=cleanliness_score,
                shape_score=shape_score,
                area_score=area_score,
                raman_priority_score=raman_priority_score,
                recommended_check=recommended_check,
                verification_reason=verification_reason,
                rank=None,
            )
        )

    return records


def rank_raman_candidates(
    flakes: Sequence[FlakeRecord],
    *,
    config: AnalysisConfig | None = None,
    top_k: int | None = None,
    target_layers: Sequence[int] | None = None,
    min_area_um2: float | None = None,
    min_confidence: float | None = None,
    exclude_border: bool | None = None,
) -> list[FlakeRecord]:
    """Filter and deterministically rank Top-K Raman/AFM verification candidates.

    Does not mutate caller-provided :class:`FlakeRecord` instances; returns new
    ranked copies with ``rank`` populated from ``1`` to ``len(shortlist)``.

    Args:
        flakes: Sequence of characterized :class:`FlakeRecord` objects.
        config: Optional :class:`AnalysisConfig`; defaults to :class:`AnalysisConfig()`.
        top_k: Optional override for maximum candidates returned (``>= 1``).
        target_layers: Optional override for target foreground class IDs.
        min_area_um2: Optional override for minimum area threshold in ``um^2`` (``>= 0``).
        min_confidence: Optional override for minimum confidence gate in ``[0, 1]``.
        exclude_border: Optional override for excluding border-touching flakes.

    Returns:
        List of up to ``top_k`` newly copied :class:`FlakeRecord` instances sorted by
        ``(-raman_priority_score, -cleanliness_score, -area_um2, flake_id)``.
    """
    cfg = config if config is not None else AnalysisConfig()
    if not isinstance(cfg, AnalysisConfig):
        raise TypeError(
            f"config must be an AnalysisConfig instance or None, "
            f"got {type(cfg).__name__}."
        )

    k = (
        cfg.top_k_raman_candidates
        if top_k is None
        else _validate_int(top_k, "top_k", min_value=1)
    )
    allowed_layers = set(
        cfg.target_layers
        if target_layers is None
        else _validate_target_layers(target_layers, cfg.num_classes, name="target_layers")
    )
    area_cutoff = (
        cfg.min_flake_area_um2
        if min_area_um2 is None
        else _validate_float(
            min_area_um2, "min_area_um2", min_value=0.0, min_inclusive=True
        )
    )
    conf_cutoff = (
        cfg.min_confidence
        if min_confidence is None
        else _validate_float(
            min_confidence,
            "min_confidence",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=True,
        )
    )
    drop_border = (
        cfg.exclude_border_flakes
        if exclude_border is None
        else _validate_bool(exclude_border, "exclude_border")
    )

    eligible: list[FlakeRecord] = []
    for idx, flake in enumerate(flakes):
        if not isinstance(flake, FlakeRecord):
            raise TypeError(
                f"flakes[{idx}] must be a FlakeRecord instance, "
                f"got {type(flake).__name__}."
            )
        if flake.class_id not in allowed_layers:
            continue
        if flake.area_um2 < area_cutoff:
            continue
        if flake.confidence < conf_cutoff:
            continue
        if drop_border and flake.touches_border:
            continue
        eligible.append(flake)

    eligible.sort(
        key=lambda f: (
            -float(f.raman_priority_score),
            -float(f.cleanliness_score),
            -float(f.area_um2),
            str(f.flake_id),
        )
    )

    return [
        replace(flake, rank=rank_idx)
        for rank_idx, flake in enumerate(eligible[:k], start=1)
    ]


def flakes_to_dataframe(flakes: Sequence[FlakeRecord]) -> pd.DataFrame:
    """Convert a sequence of :class:`FlakeRecord` items into a canonical DataFrame.

    Preserves the exact canonical :class:`FlakeRecord` column ordering even when
    ``flakes`` is empty.
    """
    rows: list[dict[str, Any]] = []
    for idx, flake in enumerate(flakes):
        if not isinstance(flake, FlakeRecord):
            raise TypeError(
                f"flakes[{idx}] must be a FlakeRecord instance, "
                f"got {type(flake).__name__}."
            )
        rows.append(flake.to_dict())
    return pd.DataFrame(rows, columns=list(_FLAKE_RECORD_COLUMNS))


def export_catalog_csv(flakes: Sequence[FlakeRecord], path: str | Path) -> Path:
    """Write a flake catalog to a UTF-8 CSV file with canonical column order."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = flakes_to_dataframe(flakes)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def export_raman_shortlist(
    candidates: Sequence[FlakeRecord],
    csv_path: str | Path,
    json_path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export Top-K Raman/AFM candidates to both CSV and strictly finite JSON.

    Args:
        candidates: Ranked :class:`FlakeRecord` shortlist.
        csv_path: Destination path for the shortlist CSV file.
        json_path: Destination path for the shortlist JSON file.
        metadata: Optional JSON-serializable metadata dictionary (e.g., model name,
            config summary, evaluation split, or timestamp).

    Returns:
        Tuple ``(csv_out_path, json_out_path)`` as :class:`pathlib.Path` objects.
    """
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError(
            f"metadata must be a mapping or None, got {type(metadata).__name__}."
        )

    csv_out = export_catalog_csv(candidates, csv_path)
    json_out = Path(json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "num_candidates": len(candidates),
        "metadata": (
            _sanitize_json_value(dict(metadata), path="metadata")
            if metadata is not None
            else {}
        ),
        "candidates": [
            cand.to_dict() if isinstance(cand, FlakeRecord) else _raise_not_record(idx, cand)
            for idx, cand in enumerate(candidates)
        ],
    }
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    json_out.write_text(serialized + "\n", encoding="utf-8")
    return csv_out, json_out


def _raise_not_record(idx: int, obj: Any) -> dict[str, Any]:
    """Helper to raise a clear TypeError inside list comprehensions."""
    raise TypeError(
        f"candidates[{idx}] must be a FlakeRecord instance, got {type(obj).__name__}."
    )
