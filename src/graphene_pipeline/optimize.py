"""Exfoliation parameter-to-yield optimization, grouped SHAP attribution, and Optuna TPE.

Completes the ``Improve`` stage of the graphene exfoliation workflow
(``Exfoliate -> Image -> Detect -> Analyse -> Improve``) by linking chip-level
flake characterization statistics from Step 4 to cleanroom mechanical exfoliation
parameters:

- :data:`EXFOLIATION_PARAM_SCHEMA`: Canonical schema for 7 cleanroom mechanical
  exfoliation knobs (tape type, substrate cleaning, post-contact bake temperature
  and dwell time, peel speed, contact pressure, and cleanroom relative humidity).
- :class:`OptimizationConfig`: Strictly validated configuration dataclass
  supporting both full YAML experiment configs (``configs/default.yaml``) and flat
  dictionaries.
- :class:`ChipYieldRecord`: Flat, JSON- and DataFrame-serializable chip summary
  combining provenance flags (``is_simulated``, ``data_source``), process inputs,
  and measured monolayer/bilayer flake yield metrics.
- :func:`compute_chip_yield_score` & :func:`aggregate_chip_yield`: Bounded
  composite yield metric in ``[0, 1]`` and direct aggregation from Step 4
  :class:`~graphene_pipeline.analyze.FlakeRecord` lists or catalog DataFrames.
- :func:`validate_exfoliation_log_df` & :func:`load_exfoliation_log_csv`: Strict
  validators for both simulated and user-uploaded real cleanroom CSV logs.
- :func:`generate_simulated_exfoliation_logs`: Empirically calibrated, explicitly
  flagged (``is_simulated=True``, ``data_source="simulated_calibrated"``)
  cleanroom exfoliation simulator grounded in mechanical exfoliation physics
  (Huang et al., *ACS Nano* 2015) with realistic stochastic cleanroom noise.
- :func:`fit_yield_surrogate`, :func:`predict_recipe_yield`, and
  :func:`predict_recipe_batch`: Leakage-free K-fold cross-validated tree surrogate
  ensembles (``GradientBoostingRegressor`` or ``RandomForestRegressor``) with
  epistemic uncertainty estimation across CV folds.
- :func:`compute_shap_importance`: Exact :class:`shap.TreeExplainer` attributions
  additively grouped back to the 7 cleanroom parameters with verified additivity.
- :func:`run_bayesian_recipe_optimization` & :func:`export_optimization_report`:
  Deterministic Optuna TPE Bayesian recipe optimization returning diverse Top-N
  cleanroom recipes and strictly finite JSON reports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from graphene_pipeline.analyze import FlakeRecord

__all__ = [
    "EXFOLIATION_PARAM_SCHEMA",
    "CATEGORICAL_PARAMS",
    "NUMERIC_PARAMS",
    "EXFOLIATION_PARAM_NAMES",
    "OptimizationConfig",
    "ChipYieldRecord",
    "YieldSurrogateBundle",
    "ShapSummary",
    "OptimizationResult",
    "validate_exfoliation_params",
    "compute_chip_yield_score",
    "aggregate_chip_yield",
    "validate_exfoliation_log_df",
    "load_exfoliation_log_csv",
    "generate_simulated_exfoliation_logs",
    "fit_yield_surrogate",
    "predict_recipe_yield",
    "predict_recipe_batch",
    "compute_shap_importance",
    "run_bayesian_recipe_optimization",
    "export_optimization_report",
]

# ---------------------------------------------------------------------------
# Canonical Cleanroom Exfoliation Parameter Schema
# ---------------------------------------------------------------------------

EXFOLIATION_PARAM_SCHEMA: dict[str, dict[str, Any]] = {
    "tape_type": {
        "type": "categorical",
        "choices": ("scotch_magic", "nitto_blue", "thermal_release"),
        "default": "nitto_blue",
        "unit": "",
        "label": "Exfoliation Tape Type",
        "description": (
            "Adhesive tape used for mechanical cleavage of HOPG/natural graphite."
        ),
    },
    "substrate_cleaning": {
        "type": "categorical",
        "choices": ("solvent_only", "uv_ozone", "o2_plasma"),
        "default": "o2_plasma",
        "unit": "",
        "label": "Substrate Surface Cleaning",
        "description": "Pre-exfoliation SiO2/Si surface activation treatment.",
    },
    "bake_temp_c": {
        "type": "float",
        "low": 25.0,
        "high": 160.0,
        "default": 100.0,
        "unit": "°C",
        "label": "Post-Contact Bake Temperature",
        "description": (
            "Hotplate annealing temperature while tape is in contact with SiO2/Si."
        ),
    },
    "bake_time_min": {
        "type": "float",
        "low": 0.0,
        "high": 15.0,
        "default": 3.0,
        "unit": "min",
        "label": "Bake Dwell Time",
        "description": "Duration of post-contact hotplate annealing.",
    },
    "peel_speed_mm_s": {
        "type": "float",
        "low": 0.5,
        "high": 25.0,
        "default": 3.0,
        "unit": "mm/s",
        "label": "Tape Peel Speed",
        "description": "Controlled tape separation velocity after contact/annealing.",
    },
    "contact_pressure_n": {
        "type": "float",
        "low": 2.0,
        "high": 30.0,
        "default": 15.0,
        "unit": "N",
        "label": "Contact Pressing Force",
        "description": "Uniform normal force applied during tape-to-substrate contact.",
    },
    "humidity_pct": {
        "type": "float",
        "low": 15.0,
        "high": 65.0,
        "default": 28.0,
        "unit": "% RH",
        "label": "Cleanroom Relative Humidity",
        "description": "Ambient cleanroom relative humidity during exfoliation.",
    },
}

CATEGORICAL_PARAMS: tuple[str, ...] = ("tape_type", "substrate_cleaning")
NUMERIC_PARAMS: tuple[str, ...] = (
    "bake_temp_c",
    "bake_time_min",
    "peel_speed_mm_s",
    "contact_pressure_n",
    "humidity_pct",
)
EXFOLIATION_PARAM_NAMES: tuple[str, ...] = CATEGORICAL_PARAMS + NUMERIC_PARAMS

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {"gradient_boosting", "random_forest"}
)

_YIELD_WEIGHT_KEY_MAP: dict[str, str] = {
    "usable_1l_area": "weight_usable_1l_area",
    "monolayer_count": "weight_monolayer_count",
    "mean_cleanliness": "weight_mean_cleanliness",
}

_SURROGATE_KEY_MAP: dict[str, str] = {
    "model_type": "model_type",
    "n_estimators": "n_estimators",
    "max_depth": "max_depth",
    "learning_rate": "learning_rate",
    "cv_folds": "cv_folds",
}

_OPTUNA_KEY_MAP: dict[str, str] = {
    "n_trials": "n_trials",
    "top_n_recipes": "top_n_recipes",
    "exploration_beta": "exploration_beta",
    "seed": "optuna_seed",
}

# Zenodo 2DMatGMM empirical fallback calibration constants (1L monolayer stats)
_DEFAULT_CAL_MEDIAN_1L_AREA_UM2: float = 123.56
_DEFAULT_CAL_CLEANLINESS_1L: float = 0.834
_DEFAULT_DIVERSITY_MIN_DISTANCE: float = 0.08
_SIMULATED_DATA_SOURCE: str = "simulated_calibrated"


# ---------------------------------------------------------------------------
# Strict Input Validation & JSON Sanitization Helpers
# ---------------------------------------------------------------------------


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
    """Validate a strict non-boolean integer within optional bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}.")
    if max_value is not None and int_val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {int_val}.")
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
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    fval = float(value)
    if min_value is not None:
        if (min_inclusive and fval < min_value) or (
            not min_inclusive and fval <= min_value
        ):
            op = ">=" if min_inclusive else ">"
            raise ValueError(f"{name} must be {op} {min_value}, got {fval}.")
    if max_value is not None:
        if (max_inclusive and fval > max_value) or (
            not max_inclusive and fval >= max_value
        ):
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


def _sanitize_json_value(value: Any, *, path: str = "report") -> Any:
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


def validate_exfoliation_params(
    params: Mapping[str, Any],
    *,
    allow_extra: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a 7-parameter cleanroom exfoliation recipe dict.

    Args:
        params: Mapping containing all 7 canonical parameters in
            :data:`EXFOLIATION_PARAM_NAMES`.
        allow_extra: If ``False`` (default), reject unexpected keys to catch
            parameter typos early. If ``True``, ignore extra keys and return only
            the 7 normalized parameters.

    Returns:
        Normalized dictionary with all 7 parameters (``str`` for categoricals,
        ``float`` for numeric knobs).

    Raises:
        ValueError: If ``params`` is not a mapping, is missing required keys,
            contains unknown keys (when ``allow_extra=False``), has invalid
            types/booleans/NaN/Inf, unknown categories, or out-of-bounds values.
    """
    if not isinstance(params, Mapping):
        raise ValueError(
            f"exfoliation_params must be a mapping, got {type(params).__name__}."
        )

    missing = [name for name in EXFOLIATION_PARAM_NAMES if name not in params]
    if missing:
        raise ValueError(f"Missing required exfoliation parameter(s): {missing}.")

    if not allow_extra:
        extra = sorted(k for k in params if k not in EXFOLIATION_PARAM_SCHEMA)
        if extra:
            raise ValueError(f"Unknown exfoliation parameter(s): {extra}.")

    normalized: dict[str, Any] = {}
    for name in EXFOLIATION_PARAM_NAMES:
        spec = EXFOLIATION_PARAM_SCHEMA[name]
        raw_val = params[name]
        if spec["type"] == "categorical":
            if not isinstance(raw_val, str) or raw_val not in spec["choices"]:
                raise ValueError(
                    f"Parameter '{name}' must be one of {spec['choices']}, "
                    f"got {raw_val!r}."
                )
            normalized[name] = raw_val
        else:
            normalized[name] = _validate_float(
                raw_val,
                name,
                min_value=float(spec["low"]),
                max_value=float(spec["high"]),
                min_inclusive=True,
                max_inclusive=True,
            )
    return normalized


# ---------------------------------------------------------------------------
# Configuration & Data Records
# ---------------------------------------------------------------------------


@dataclass
class OptimizationConfig:
    """Validated configuration for exfoliation yield scoring, surrogates, and Optuna."""

    is_simulated: bool = True
    n_simulated_chips: int = 120
    seed: int = 42
    usable_min_area_um2: float = 50.0
    usable_min_cleanliness: float = 0.65
    area_reference_um2: float = 2000.0
    count_reference: int = 6
    weight_usable_1l_area: float = 0.45
    weight_monolayer_count: float = 0.30
    weight_mean_cleanliness: float = 0.25
    model_type: str = "gradient_boosting"
    n_estimators: int = 200
    max_depth: int = 4
    learning_rate: float = 0.05
    cv_folds: int = 5
    n_trials: int = 80
    top_n_recipes: int = 5
    exploration_beta: float = 0.0
    optuna_seed: int = 42

    def __post_init__(self) -> None:
        self.is_simulated = _validate_bool(self.is_simulated, "is_simulated")
        self.n_simulated_chips = _validate_int(
            self.n_simulated_chips, "n_simulated_chips", min_value=1
        )
        self.seed = _validate_int(self.seed, "seed", min_value=0)
        self.usable_min_area_um2 = _validate_float(
            self.usable_min_area_um2,
            "usable_min_area_um2",
            min_value=0.0,
            min_inclusive=False,
        )
        self.usable_min_cleanliness = _validate_float(
            self.usable_min_cleanliness,
            "usable_min_cleanliness",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=True,
        )
        self.area_reference_um2 = _validate_float(
            self.area_reference_um2,
            "area_reference_um2",
            min_value=0.0,
            min_inclusive=False,
        )
        self.count_reference = _validate_int(
            self.count_reference, "count_reference", min_value=1
        )
        self.weight_usable_1l_area = _validate_float(
            self.weight_usable_1l_area,
            "weight_usable_1l_area",
            min_value=0.0,
            min_inclusive=True,
        )
        self.weight_monolayer_count = _validate_float(
            self.weight_monolayer_count,
            "weight_monolayer_count",
            min_value=0.0,
            min_inclusive=True,
        )
        self.weight_mean_cleanliness = _validate_float(
            self.weight_mean_cleanliness,
            "weight_mean_cleanliness",
            min_value=0.0,
            min_inclusive=True,
        )
        weight_sum = (
            self.weight_usable_1l_area
            + self.weight_monolayer_count
            + self.weight_mean_cleanliness
        )
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError(
                "Yield weights (weight_usable_1l_area, weight_monolayer_count, "
                f"weight_mean_cleanliness) must have a finite positive sum, "
                f"got {weight_sum!r}."
            )

        if not isinstance(self.model_type, str) or (
            self.model_type not in _SUPPORTED_MODEL_TYPES
        ):
            raise ValueError(
                f"model_type must be one of {sorted(_SUPPORTED_MODEL_TYPES)}, "
                f"got {self.model_type!r}."
            )
        self.n_estimators = _validate_int(
            self.n_estimators, "n_estimators", min_value=1
        )
        self.max_depth = _validate_int(self.max_depth, "max_depth", min_value=1)
        self.learning_rate = _validate_float(
            self.learning_rate,
            "learning_rate",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=False,
            max_inclusive=True,
        )
        self.cv_folds = _validate_int(self.cv_folds, "cv_folds", min_value=2)
        self.n_trials = _validate_int(self.n_trials, "n_trials", min_value=1)
        self.top_n_recipes = _validate_int(
            self.top_n_recipes, "top_n_recipes", min_value=1
        )
        self.exploration_beta = _validate_float(
            self.exploration_beta,
            "exploration_beta",
            min_value=0.0,
            min_inclusive=True,
        )
        self.optuna_seed = _validate_int(self.optuna_seed, "optuna_seed", min_value=0)

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> OptimizationConfig:
        """Build an :class:`OptimizationConfig` from a full YAML dict or flat dict.

        Supports:
        - Full experiment YAML dictionaries containing an ``"optimization"``
          section (with optional nested ``yield_weights``, ``surrogate``, and
          ``optuna`` sub-mappings, and fallback top-level ``"seed"``).
        - Flat dictionaries using direct field names and/or nested
          ``yield_weights``, ``surrogate``, ``optuna`` blocks.
        """
        if not isinstance(cfg, Mapping):
            raise ValueError(f"cfg must be a mapping, got {type(cfg).__name__}.")

        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}

        def _apply_submapping(
            raw: Any,
            section_name: str,
            key_map: Mapping[str, str],
        ) -> None:
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"{section_name} must be a mapping, got {type(raw).__name__}."
                )
            unknown = sorted(k for k in raw if k not in key_map)
            if unknown:
                raise ValueError(f"Unknown key(s) in {section_name}: {unknown}.")
            for src_key, dst_attr in key_map.items():
                if src_key in raw:
                    kwargs[dst_attr] = raw[src_key]

        if "optimization" in cfg:
            if not isinstance(cfg["optimization"], Mapping):
                raise ValueError(
                    "optimization section must be a mapping, got "
                    f"{type(cfg['optimization']).__name__}."
                )
            if "seed" in cfg and "seed" not in cfg["optimization"]:
                kwargs["seed"] = cfg["seed"]
            opt_cfg = cfg["optimization"]
        else:
            opt_cfg = cfg

        if "yield_weights" in opt_cfg:
            _apply_submapping(
                opt_cfg["yield_weights"], "yield_weights", _YIELD_WEIGHT_KEY_MAP
            )
        if "surrogate" in opt_cfg:
            _apply_submapping(opt_cfg["surrogate"], "surrogate", _SURROGATE_KEY_MAP)
        if "optuna" in opt_cfg:
            _apply_submapping(opt_cfg["optuna"], "optuna", _OPTUNA_KEY_MAP)

        for key, val in opt_cfg.items():
            if key in valid_names:
                kwargs[key] = val

        # If caller supplied seed but omitted optuna_seed, inherit seed cleanly.
        if "seed" in kwargs and "optuna_seed" not in kwargs:
            kwargs["optuna_seed"] = kwargs["seed"]

        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a strictly finite, JSON-safe dictionary."""
        return {
            "is_simulated": bool(self.is_simulated),
            "n_simulated_chips": int(self.n_simulated_chips),
            "seed": int(self.seed),
            "usable_min_area_um2": float(self.usable_min_area_um2),
            "usable_min_cleanliness": float(self.usable_min_cleanliness),
            "area_reference_um2": float(self.area_reference_um2),
            "count_reference": int(self.count_reference),
            "weight_usable_1l_area": float(self.weight_usable_1l_area),
            "weight_monolayer_count": float(self.weight_monolayer_count),
            "weight_mean_cleanliness": float(self.weight_mean_cleanliness),
            "model_type": str(self.model_type),
            "n_estimators": int(self.n_estimators),
            "max_depth": int(self.max_depth),
            "learning_rate": float(self.learning_rate),
            "cv_folds": int(self.cv_folds),
            "n_trials": int(self.n_trials),
            "top_n_recipes": int(self.top_n_recipes),
            "exploration_beta": float(self.exploration_beta),
            "optuna_seed": int(self.optuna_seed),
        }


@dataclass
class ChipYieldRecord:
    """Flat, JSON- and DataFrame-serializable chip-level exfoliation & yield record."""

    chip_id: str
    data_source: str
    is_simulated: bool
    n_frames_scanned: int
    tape_type: str
    substrate_cleaning: str
    bake_temp_c: float
    bake_time_min: float
    peel_speed_mm_s: float
    contact_pressure_n: float
    humidity_pct: float
    total_flakes: int
    monolayer_count: int
    usable_monolayer_count: int
    bilayer_count: int
    total_1l_area_um2: float
    usable_1l_area_um2: float
    max_1l_area_um2: float
    mean_1l_cleanliness: float
    yield_score: float

    def __post_init__(self) -> None:
        self.chip_id = _validate_nonempty_str(self.chip_id, "chip_id")
        self.data_source = _validate_nonempty_str(self.data_source, "data_source")
        self.is_simulated = _validate_bool(self.is_simulated, "is_simulated")
        self.n_frames_scanned = _validate_int(
            self.n_frames_scanned, "n_frames_scanned", min_value=1
        )

        validated_params = validate_exfoliation_params(
            {
                "tape_type": self.tape_type,
                "substrate_cleaning": self.substrate_cleaning,
                "bake_temp_c": self.bake_temp_c,
                "bake_time_min": self.bake_time_min,
                "peel_speed_mm_s": self.peel_speed_mm_s,
                "contact_pressure_n": self.contact_pressure_n,
                "humidity_pct": self.humidity_pct,
            }
        )
        self.tape_type = validated_params["tape_type"]
        self.substrate_cleaning = validated_params["substrate_cleaning"]
        self.bake_temp_c = validated_params["bake_temp_c"]
        self.bake_time_min = validated_params["bake_time_min"]
        self.peel_speed_mm_s = validated_params["peel_speed_mm_s"]
        self.contact_pressure_n = validated_params["contact_pressure_n"]
        self.humidity_pct = validated_params["humidity_pct"]

        self.total_flakes = _validate_int(
            self.total_flakes, "total_flakes", min_value=0
        )
        self.monolayer_count = _validate_int(
            self.monolayer_count, "monolayer_count", min_value=0
        )
        self.usable_monolayer_count = _validate_int(
            self.usable_monolayer_count, "usable_monolayer_count", min_value=0
        )
        self.bilayer_count = _validate_int(
            self.bilayer_count, "bilayer_count", min_value=0
        )
        if self.usable_monolayer_count > self.monolayer_count:
            raise ValueError(
                f"usable_monolayer_count ({self.usable_monolayer_count}) cannot exceed "
                f"monolayer_count ({self.monolayer_count})."
            )
        if self.monolayer_count + self.bilayer_count > self.total_flakes:
            raise ValueError(
                f"monolayer_count + bilayer_count "
                f"({self.monolayer_count + self.bilayer_count}) cannot exceed "
                f"total_flakes ({self.total_flakes})."
            )

        self.total_1l_area_um2 = _validate_float(
            self.total_1l_area_um2, "total_1l_area_um2", min_value=0.0
        )
        self.usable_1l_area_um2 = _validate_float(
            self.usable_1l_area_um2, "usable_1l_area_um2", min_value=0.0
        )
        self.max_1l_area_um2 = _validate_float(
            self.max_1l_area_um2, "max_1l_area_um2", min_value=0.0
        )
        if self.usable_1l_area_um2 > self.total_1l_area_um2 + 1e-6:
            raise ValueError(
                f"usable_1l_area_um2 ({self.usable_1l_area_um2}) cannot exceed "
                f"total_1l_area_um2 ({self.total_1l_area_um2})."
            )
        if self.max_1l_area_um2 > self.total_1l_area_um2 + 1e-6:
            raise ValueError(
                f"max_1l_area_um2 ({self.max_1l_area_um2}) cannot exceed "
                f"total_1l_area_um2 ({self.total_1l_area_um2})."
            )
        self.mean_1l_cleanliness = _validate_float(
            self.mean_1l_cleanliness,
            "mean_1l_cleanliness",
            min_value=0.0,
            max_value=1.0,
        )
        self.yield_score = _validate_float(
            self.yield_score,
            "yield_score",
            min_value=0.0,
            max_value=1.0,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a strictly finite, JSON-serializable native Python dict."""
        return {
            "chip_id": str(self.chip_id),
            "data_source": str(self.data_source),
            "is_simulated": bool(self.is_simulated),
            "n_frames_scanned": int(self.n_frames_scanned),
            "tape_type": str(self.tape_type),
            "substrate_cleaning": str(self.substrate_cleaning),
            "bake_temp_c": float(self.bake_temp_c),
            "bake_time_min": float(self.bake_time_min),
            "peel_speed_mm_s": float(self.peel_speed_mm_s),
            "contact_pressure_n": float(self.contact_pressure_n),
            "humidity_pct": float(self.humidity_pct),
            "total_flakes": int(self.total_flakes),
            "monolayer_count": int(self.monolayer_count),
            "usable_monolayer_count": int(self.usable_monolayer_count),
            "bilayer_count": int(self.bilayer_count),
            "total_1l_area_um2": float(self.total_1l_area_um2),
            "usable_1l_area_um2": float(self.usable_1l_area_um2),
            "max_1l_area_um2": float(self.max_1l_area_um2),
            "mean_1l_cleanliness": float(self.mean_1l_cleanliness),
            "yield_score": float(self.yield_score),
        }


_CHIP_YIELD_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(ChipYieldRecord))
_MINIMAL_LOG_COLUMNS: tuple[str, ...] = (
    "chip_id",
    *EXFOLIATION_PARAM_NAMES,
    "yield_score",
)


@dataclass
class YieldSurrogateBundle:
    """Cross-validated tree surrogate ensemble and out-of-fold evaluation bundle."""

    config: OptimizationConfig
    model_type: str
    feature_names: tuple[str, ...]
    transformed_feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    numeric_features: tuple[str, ...]
    full_pipeline: Pipeline
    fold_pipelines: tuple[Pipeline, ...]
    cv_r2: float
    cv_mae: float
    cv_rmse: float
    fold_r2_scores: tuple[float, ...]
    oof_predictions: np.ndarray
    train_r2: float
    n_samples: int
    is_simulated_data: bool
    data_sources: tuple[str, ...]
    baseline_mean_yield: float
    baseline_std_yield: float
    baseline_best_yield: float
    baseline_best_recipe: dict[str, Any]


@dataclass
class ShapSummary:
    """Exact TreeExplainer SHAP values additively grouped to cleanroom parameters."""

    expected_value: float
    feature_names: tuple[str, ...]
    transformed_feature_names: tuple[str, ...]
    raw_shap_values: np.ndarray
    grouped_shap_values: np.ndarray
    mean_abs_shap: dict[str, float]
    ranked_features: tuple[str, ...]
    max_additivity_error: float
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary statistics (excluding large per-row matrices) to dict."""
        return {
            "expected_value": float(self.expected_value),
            "feature_names": list(self.feature_names),
            "mean_abs_shap": {
                str(k): float(v) for k, v in self.mean_abs_shap.items()
            },
            "ranked_features": list(self.ranked_features),
            "max_additivity_error": float(self.max_additivity_error),
            "n_samples": int(self.n_samples),
        }


@dataclass
class OptimizationResult:
    """Results from Optuna TPE Bayesian exfoliation recipe optimization."""

    best_recipe: dict[str, Any]
    best_predicted_yield: float
    best_predicted_std: float
    top_recipes: list[dict[str, Any]]
    trial_history: pd.DataFrame
    baseline_mean_yield: float
    baseline_best_yield: float
    lift_vs_baseline_mean: float
    lift_vs_baseline_mean_pct: float
    lift_vs_baseline_best: float
    lift_vs_baseline_best_pct: float
    n_trials: int
    exploration_beta: float
    seed: int


# ---------------------------------------------------------------------------
# Yield Scoring & Step 4 Flake Aggregation
# ---------------------------------------------------------------------------


def compute_chip_yield_score(
    usable_1l_area_um2: float,
    usable_monolayer_count: int,
    mean_1l_cleanliness: float,
    config: OptimizationConfig | None = None,
) -> float:
    """Compute a bounded, monotonic chip-level monolayer yield score in ``[0, 1]``.

    Combines log-saturated usable ``1L`` area, linearly saturated usable ``1L``
    monolayer count, and mean interior ``1L`` cleanliness using the normalized
    weights from ``config``. Returns ``0.0`` whenever a chip contains zero usable
    monolayers (``usable_monolayer_count == 0`` or ``usable_1l_area_um2 <= 0``).

    Args:
        usable_1l_area_um2: Total area (um^2) of usable ``1L`` monolayers (``>= 0``).
        usable_monolayer_count: Number of usable ``1L`` monolayers (``>= 0``).
        mean_1l_cleanliness: Mean interior cleanliness score in ``[0, 1]``.
        config: Optional :class:`OptimizationConfig`. Uses defaults if ``None``.

    Returns:
        Composite yield score strictly in ``[0.0, 1.0]``.
    """
    cfg = OptimizationConfig() if config is None else config
    if not isinstance(cfg, OptimizationConfig):
        raise ValueError(
            f"config must be an OptimizationConfig or None, got {type(cfg).__name__}."
        )

    area_val = _validate_float(
        usable_1l_area_um2, "usable_1l_area_um2", min_value=0.0
    )
    count_val = _validate_int(
        usable_monolayer_count, "usable_monolayer_count", min_value=0
    )
    clean_val = _validate_float(
        mean_1l_cleanliness,
        "mean_1l_cleanliness",
        min_value=0.0,
        max_value=1.0,
    )

    if count_val == 0 or area_val <= 0.0:
        return 0.0

    area_scale = cfg.usable_min_area_um2
    denom = math.log1p(cfg.area_reference_um2 / area_scale)
    area_term = (
        1.0
        if denom <= 0.0
        else float(np.clip(math.log1p(area_val / area_scale) / denom, 0.0, 1.0))
    )
    count_term = float(np.clip(count_val / float(cfg.count_reference), 0.0, 1.0))
    clean_term = float(np.clip(clean_val, 0.0, 1.0))

    weight_sum = (
        cfg.weight_usable_1l_area
        + cfg.weight_monolayer_count
        + cfg.weight_mean_cleanliness
    )
    score = (
        cfg.weight_usable_1l_area * area_term
        + cfg.weight_monolayer_count * count_term
        + cfg.weight_mean_cleanliness * clean_term
    ) / weight_sum
    return float(np.clip(score, 0.0, 1.0))


def aggregate_chip_yield(
    flakes: Sequence[FlakeRecord] | pd.DataFrame,
    chip_id: str,
    exfoliation_params: Mapping[str, Any],
    *,
    n_frames_scanned: int | None = None,
    data_source: str = "cleanroom_experiment",
    is_simulated: bool = False,
    config: OptimizationConfig | None = None,
) -> ChipYieldRecord:
    """Aggregate Step 4 flake characterization outputs into a :class:`ChipYieldRecord`.

    Accepts either a sequence of :class:`~graphene_pipeline.analyze.FlakeRecord`
    objects or a Step 4 flake catalog :class:`pandas.DataFrame` (such as the
    output of :func:`~graphene_pipeline.analyze.flakes_to_dataframe` or
    ``outputs/catalogs/flake_catalog_*.csv``).

    A monolayer (``class_id == 1``) is counted as *usable* when both
    ``area_um2 >= config.usable_min_area_um2`` and
    ``cleanliness_score >= config.usable_min_cleanliness``. ``mean_1l_cleanliness``
    is averaged over usable ``1L`` flakes when at least one usable monolayer is
    present, otherwise over all ``1L`` flakes (or ``0.0`` when none exist).

    Args:
        flakes: Sequence of :class:`FlakeRecord` instances or a DataFrame with
            columns ``class_id``, ``area_um2``, and ``cleanliness_score`` (and
            optionally ``image_id``).
        chip_id: Non-empty chip identifier string.
        exfoliation_params: Mapping with all 7 cleanroom parameters.
        n_frames_scanned: Optional number of scanned microscope FOVs (``>= 1``).
            If omitted, inferred from unique ``image_id`` entries (minimum ``1``).
        data_source: Provenance label (default ``"cleanroom_experiment"``).
        is_simulated: Explicit simulated-data provenance flag (default ``False``).
        config: Optional :class:`OptimizationConfig`. Uses defaults if ``None``.

    Returns:
        Validated :class:`ChipYieldRecord`.
    """
    cfg = OptimizationConfig() if config is None else config
    if not isinstance(cfg, OptimizationConfig):
        raise ValueError(
            f"config must be an OptimizationConfig or None, got {type(cfg).__name__}."
        )

    chip_id_str = _validate_nonempty_str(chip_id, "chip_id")
    data_source_str = _validate_nonempty_str(data_source, "data_source")
    is_sim_flag = _validate_bool(is_simulated, "is_simulated")
    params = validate_exfoliation_params(exfoliation_params)

    class_ids: list[int] = []
    areas_um2: list[float] = []
    cleanliness_vals: list[float] = []
    image_ids: set[str] = set()

    if isinstance(flakes, pd.DataFrame):
        required_cols = ("class_id", "area_um2", "cleanliness_score")
        missing_cols = [c for c in required_cols if c not in flakes.columns]
        if missing_cols:
            raise ValueError(
                f"Flake catalog DataFrame is missing required column(s): {missing_cols}."
            )
        has_image_id = "image_id" in flakes.columns
        for row_idx, row in enumerate(flakes.itertuples(index=False)):
            raw_cid = getattr(row, "class_id")
            if isinstance(raw_cid, (bool, np.bool_)):
                raise ValueError(
                    f"Row {row_idx}: class_id must be an integer, got {raw_cid!r}."
                )
            if isinstance(raw_cid, (float, np.floating)):
                if not math.isfinite(float(raw_cid)) or not float(raw_cid).is_integer():
                    raise ValueError(
                        f"Row {row_idx}: class_id must be an integer, got {raw_cid!r}."
                    )
                cid = int(raw_cid)
            else:
                cid = _validate_int(raw_cid, f"row[{row_idx}].class_id", min_value=0)
            if cid < 0:
                raise ValueError(
                    f"Row {row_idx}: class_id must be >= 0, got {cid}."
                )
            area = _validate_float(
                getattr(row, "area_um2"),
                f"row[{row_idx}].area_um2",
                min_value=0.0,
            )
            clean = _validate_float(
                getattr(row, "cleanliness_score"),
                f"row[{row_idx}].cleanliness_score",
                min_value=0.0,
                max_value=1.0,
            )
            class_ids.append(cid)
            areas_um2.append(area)
            cleanliness_vals.append(clean)
            if has_image_id:
                img_val = getattr(row, "image_id")
                if pd.notna(img_val) and str(img_val).strip():
                    image_ids.add(str(img_val))
    elif isinstance(flakes, Sequence) and not isinstance(flakes, (str, bytes)):
        for idx, rec in enumerate(flakes):
            if not isinstance(rec, FlakeRecord):
                raise ValueError(
                    f"flakes[{idx}] must be a FlakeRecord, got {type(rec).__name__}."
                )
            cid = _validate_int(rec.class_id, f"flakes[{idx}].class_id", min_value=0)
            area = _validate_float(
                rec.area_um2, f"flakes[{idx}].area_um2", min_value=0.0
            )
            clean = _validate_float(
                rec.cleanliness_score,
                f"flakes[{idx}].cleanliness_score",
                min_value=0.0,
                max_value=1.0,
            )
            class_ids.append(cid)
            areas_um2.append(area)
            cleanliness_vals.append(clean)
            if isinstance(rec.image_id, str) and rec.image_id.strip():
                image_ids.add(rec.image_id)
    else:
        raise ValueError(
            "flakes must be a Sequence[FlakeRecord] or pandas.DataFrame, "
            f"got {type(flakes).__name__}."
        )

    if n_frames_scanned is None:
        inferred_frames = max(1, len(image_ids))
    else:
        inferred_frames = _validate_int(
            n_frames_scanned, "n_frames_scanned", min_value=1
        )

    total_flakes = len(class_ids)
    all_1l_areas: list[float] = []
    all_1l_clean: list[float] = []
    usable_1l_areas: list[float] = []
    usable_1l_clean: list[float] = []
    bilayer_count = 0

    for cid, area, clean in zip(class_ids, areas_um2, cleanliness_vals):
        if cid == 1:
            all_1l_areas.append(area)
            all_1l_clean.append(clean)
            if (
                area >= cfg.usable_min_area_um2
                and clean >= cfg.usable_min_cleanliness
            ):
                usable_1l_areas.append(area)
                usable_1l_clean.append(clean)
        elif cid == 2:
            bilayer_count += 1

    monolayer_count = len(all_1l_areas)
    usable_monolayer_count = len(usable_1l_areas)
    total_1l_area_um2 = float(sum(all_1l_areas))
    usable_1l_area_um2 = float(sum(usable_1l_areas))
    max_1l_area_um2 = float(max(all_1l_areas)) if all_1l_areas else 0.0

    if usable_1l_clean:
        mean_1l_cleanliness = float(np.mean(usable_1l_clean))
    elif all_1l_clean:
        mean_1l_cleanliness = float(np.mean(all_1l_clean))
    else:
        mean_1l_cleanliness = 0.0

    yield_score = compute_chip_yield_score(
        usable_1l_area_um2=usable_1l_area_um2,
        usable_monolayer_count=usable_monolayer_count,
        mean_1l_cleanliness=mean_1l_cleanliness,
        config=cfg,
    )

    return ChipYieldRecord(
        chip_id=chip_id_str,
        data_source=data_source_str,
        is_simulated=is_sim_flag,
        n_frames_scanned=inferred_frames,
        tape_type=params["tape_type"],
        substrate_cleaning=params["substrate_cleaning"],
        bake_temp_c=params["bake_temp_c"],
        bake_time_min=params["bake_time_min"],
        peel_speed_mm_s=params["peel_speed_mm_s"],
        contact_pressure_n=params["contact_pressure_n"],
        humidity_pct=params["humidity_pct"],
        total_flakes=total_flakes,
        monolayer_count=monolayer_count,
        usable_monolayer_count=usable_monolayer_count,
        bilayer_count=bilayer_count,
        total_1l_area_um2=total_1l_area_um2,
        usable_1l_area_um2=usable_1l_area_um2,
        max_1l_area_um2=max_1l_area_um2,
        mean_1l_cleanliness=mean_1l_cleanliness,
        yield_score=yield_score,
    )


# ---------------------------------------------------------------------------
# Exfoliation Log DataFrame Validation & CSV Loading
# ---------------------------------------------------------------------------


def _validate_numeric_series(
    series: pd.Series,
    col_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    integer_only: bool = False,
) -> np.ndarray:
    """Strictly validate a DataFrame column as finite non-boolean numeric values."""
    if series.dtype == bool or pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(
            f"Column '{col_name}' must contain numeric values, got boolean dtype."
        )

    values: list[float] = []
    for idx, raw in enumerate(series.tolist()):
        if raw is None or (isinstance(raw, (float, np.floating)) and np.isnan(raw)):
            raise ValueError(
                f"Column '{col_name}' contains missing/NaN value at row {idx}."
            )
        if pd.isna(raw):
            raise ValueError(
                f"Column '{col_name}' contains missing value at row {idx}."
            )
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError(
                f"Column '{col_name}' contains boolean {raw!r} at row {idx}; "
                "expected numeric value."
            )
        if not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"Column '{col_name}' contains non-numeric value {raw!r} at row {idx}."
            )
        fval = float(raw)
        if not math.isfinite(fval):
            raise ValueError(
                f"Column '{col_name}' contains non-finite value {raw!r} at row {idx}."
            )
        if integer_only and not fval.is_integer():
            raise ValueError(
                f"Column '{col_name}' must contain integers, got {raw!r} at row {idx}."
            )
        if min_value is not None and fval < min_value:
            raise ValueError(
                f"Column '{col_name}' value {fval} at row {idx} is below "
                f"minimum {min_value}."
            )
        if max_value is not None and fval > max_value:
            raise ValueError(
                f"Column '{col_name}' value {fval} at row {idx} exceeds "
                f"maximum {max_value}."
            )
        values.append(fval)

    dtype = np.int64 if integer_only else np.float64
    return np.asarray(values, dtype=dtype)


def _validate_feature_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that ``df`` contains all 7 cleanroom parameters with legal values."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"Expected a pandas.DataFrame, got {type(df).__name__}."
        )
    if len(df) == 0:
        raise ValueError("DataFrame must contain at least one row.")

    missing = [c for c in EXFOLIATION_PARAM_NAMES if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required exfoliation parameter column(s): {missing}."
        )

    out = df.copy()
    for col in CATEGORICAL_PARAMS:
        choices = set(EXFOLIATION_PARAM_SCHEMA[col]["choices"])
        raw_vals = out[col].tolist()
        cleaned: list[str] = []
        for idx, val in enumerate(raw_vals):
            if not isinstance(val, str) or val not in choices:
                raise ValueError(
                    f"Column '{col}' has invalid category {val!r} at row {idx}; "
                    f"allowed choices: {EXFOLIATION_PARAM_SCHEMA[col]['choices']}."
                )
            cleaned.append(val)
        out[col] = cleaned

    for col in NUMERIC_PARAMS:
        spec = EXFOLIATION_PARAM_SCHEMA[col]
        arr = _validate_numeric_series(
            out[col],
            col,
            min_value=float(spec["low"]),
            max_value=float(spec["high"]),
            integer_only=False,
        )
        out[col] = arr

    return out


def validate_exfoliation_log_df(
    df: pd.DataFrame,
    *,
    require_full_schema: bool = False,
) -> pd.DataFrame:
    """Validate a chip-level exfoliation log DataFrame (simulated or real cleanroom).

    Checks required columns, unique non-empty ``chip_id`` values, allowed
    categorical choices, numeric bounds (rejecting booleans, NaN, and Inf),
    ``yield_score`` in ``[0, 1]``, and any optional ``ChipYieldRecord`` columns
    that are present.

    Args:
        df: Input DataFrame containing chip exfoliation parameters and yield.
        require_full_schema: If ``True``, require all 20 columns of
            :class:`ChipYieldRecord`. If ``False`` (default), require at least
            ``chip_id``, all 7 parameters in :data:`EXFOLIATION_PARAM_NAMES`,
            and ``yield_score`` (while still strictly validating any optional
            columns present).

    Returns:
        Validated copy of ``df`` with canonical dtypes.

    Raises:
        ValueError: If validation fails on schema, types, bounds, or duplicates.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"Exfoliation log must be a pandas.DataFrame, got {type(df).__name__}."
        )
    if len(df) == 0:
        raise ValueError("Exfoliation log DataFrame must be non-empty.")

    req_cols = _CHIP_YIELD_COLUMNS if require_full_schema else _MINIMAL_LOG_COLUMNS
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Exfoliation log is missing required column(s): {missing}."
        )

    out = _validate_feature_df(df)

    # Validate unique non-empty chip_id
    chip_ids: list[str] = []
    seen_ids: set[str] = set()
    for idx, raw_id in enumerate(out["chip_id"].tolist()):
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(
                f"Column 'chip_id' must contain non-empty strings, got {raw_id!r} "
                f"at row {idx}."
            )
        if raw_id in seen_ids:
            raise ValueError(f"Duplicate chip_id {raw_id!r} detected at row {idx}.")
        seen_ids.add(raw_id)
        chip_ids.append(raw_id)
    out["chip_id"] = chip_ids

    out["yield_score"] = _validate_numeric_series(
        out["yield_score"], "yield_score", min_value=0.0, max_value=1.0
    )

    if "is_simulated" in out.columns:
        sim_vals: list[bool] = []
        for idx, val in enumerate(out["is_simulated"].tolist()):
            if not isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"Column 'is_simulated' must contain booleans, got {val!r} "
                    f"at row {idx}."
                )
            sim_vals.append(bool(val))
        out["is_simulated"] = sim_vals

    if "data_source" in out.columns:
        sources: list[str] = []
        for idx, val in enumerate(out["data_source"].tolist()):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Column 'data_source' must contain non-empty strings, "
                    f"got {val!r} at row {idx}."
                )
            sources.append(val)
        out["data_source"] = sources

    if "n_frames_scanned" in out.columns:
        out["n_frames_scanned"] = _validate_numeric_series(
            out["n_frames_scanned"],
            "n_frames_scanned",
            min_value=1,
            integer_only=True,
        )

    for int_col in (
        "total_flakes",
        "monolayer_count",
        "usable_monolayer_count",
        "bilayer_count",
    ):
        if int_col in out.columns:
            out[int_col] = _validate_numeric_series(
                out[int_col], int_col, min_value=0, integer_only=True
            )

    for area_col in ("total_1l_area_um2", "usable_1l_area_um2", "max_1l_area_um2"):
        if area_col in out.columns:
            out[area_col] = _validate_numeric_series(
                out[area_col], area_col, min_value=0.0
            )

    if "mean_1l_cleanliness" in out.columns:
        out["mean_1l_cleanliness"] = _validate_numeric_series(
            out["mean_1l_cleanliness"],
            "mean_1l_cleanliness",
            min_value=0.0,
            max_value=1.0,
        )

    # Cross-column physical consistency checks when optional columns are present
    if {"usable_monolayer_count", "monolayer_count"}.issubset(out.columns):
        bad = out["usable_monolayer_count"] > out["monolayer_count"]
        if bool(bad.any()):
            bad_idx = int(np.flatnonzero(bad.to_numpy())[0])
            raise ValueError(
                f"Row {bad_idx}: usable_monolayer_count cannot exceed monolayer_count."
            )
    if {"monolayer_count", "bilayer_count", "total_flakes"}.issubset(out.columns):
        bad = (out["monolayer_count"] + out["bilayer_count"]) > out["total_flakes"]
        if bool(bad.any()):
            bad_idx = int(np.flatnonzero(bad.to_numpy())[0])
            raise ValueError(
                f"Row {bad_idx}: monolayer_count + bilayer_count cannot exceed "
                "total_flakes."
            )
    if {"usable_1l_area_um2", "total_1l_area_um2"}.issubset(out.columns):
        bad = out["usable_1l_area_um2"] > out["total_1l_area_um2"] + 1e-6
        if bool(bad.any()):
            bad_idx = int(np.flatnonzero(bad.to_numpy())[0])
            raise ValueError(
                f"Row {bad_idx}: usable_1l_area_um2 cannot exceed total_1l_area_um2."
            )
    if {"max_1l_area_um2", "total_1l_area_um2"}.issubset(out.columns):
        bad = out["max_1l_area_um2"] > out["total_1l_area_um2"] + 1e-6
        if bool(bad.any()):
            bad_idx = int(np.flatnonzero(bad.to_numpy())[0])
            raise ValueError(
                f"Row {bad_idx}: max_1l_area_um2 cannot exceed total_1l_area_um2."
            )

    return out


def load_exfoliation_log_csv(
    path: str | Path,
    *,
    require_full_schema: bool = False,
) -> pd.DataFrame:
    """Load and strictly validate a cleanroom exfoliation log CSV file.

    Args:
        path: Path to a CSV file containing chip exfoliation parameters and yield.
        require_full_schema: Passed through to :func:`validate_exfoliation_log_df`.

    Returns:
        Validated :class:`pandas.DataFrame`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``path`` is not a file or validation fails.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Exfoliation log CSV not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Exfoliation log path is not a file: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"chip_id": str, "data_source": str})
    return validate_exfoliation_log_df(df, require_full_schema=require_full_schema)


# ---------------------------------------------------------------------------
# Empirically Calibrated Cleanroom Exfoliation Simulator
# ---------------------------------------------------------------------------


def _load_zenodo_calibration(
    calibration_csv: str | Path | Sequence[str | Path] | None,
) -> tuple[float, float]:
    """Extract empirical 1L median area (um^2) and mean cleanliness from CSV(s)."""
    if calibration_csv is None:
        return _DEFAULT_CAL_MEDIAN_1L_AREA_UM2, _DEFAULT_CAL_CLEANLINESS_1L

    if isinstance(calibration_csv, (str, Path)):
        paths = [Path(calibration_csv)]
    elif isinstance(calibration_csv, Sequence):
        if len(calibration_csv) == 0:
            raise ValueError("calibration_csv sequence must not be empty.")
        paths = [Path(p) for p in calibration_csv]
    else:
        raise ValueError(
            "calibration_csv must be a path, sequence of paths, or None, "
            f"got {type(calibration_csv).__name__}."
        )

    monolayer_areas: list[np.ndarray] = []
    monolayer_clean: list[np.ndarray] = []

    for csv_path in paths:
        if not csv_path.exists():
            raise FileNotFoundError(f"Calibration CSV not found: {csv_path}")
        if not csv_path.is_file():
            raise ValueError(f"Calibration CSV path is not a file: {csv_path}")
        cal_df = pd.read_csv(csv_path)
        if "area_um2" not in cal_df.columns:
            raise ValueError(
                f"Calibration CSV '{csv_path}' is missing required column 'area_um2'."
            )
        subset = (
            cal_df.loc[cal_df["class_id"] == 1]
            if "class_id" in cal_df.columns
            else cal_df
        )
        valid_areas = pd.to_numeric(subset["area_um2"], errors="coerce").dropna()
        valid_areas = valid_areas[np.isfinite(valid_areas) & (valid_areas > 0.0)]
        if len(valid_areas) > 0:
            monolayer_areas.append(valid_areas.to_numpy(dtype=np.float64))

        if "cleanliness_score" in subset.columns:
            valid_clean = pd.to_numeric(
                subset["cleanliness_score"], errors="coerce"
            ).dropna()
            valid_clean = valid_clean[
                np.isfinite(valid_clean)
                & (valid_clean >= 0.0)
                & (valid_clean <= 1.0)
            ]
            if len(valid_clean) > 0:
                monolayer_clean.append(valid_clean.to_numpy(dtype=np.float64))

    median_area = (
        float(np.median(np.concatenate(monolayer_areas)))
        if monolayer_areas
        else _DEFAULT_CAL_MEDIAN_1L_AREA_UM2
    )
    mean_clean = (
        float(np.mean(np.concatenate(monolayer_clean)))
        if monolayer_clean
        else _DEFAULT_CAL_CLEANLINESS_1L
    )
    return median_area, mean_clean


def _sigmoid(x: float) -> float:
    """Numerically stable scalar logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _evaluate_cleanroom_physics(
    params: Mapping[str, Any],
    *,
    cal_cleanliness: float,
) -> tuple[float, float]:
    """Compute latent adhesion & interior cleanliness from cleanroom physics.

    Inspired by mechanical exfoliation mechanics (Huang et al., *ACS Nano* 2015):
    - ``o2_plasma`` surface activation + ~100-110 °C brief annealing (~2-5 min)
      synergistically boosts graphene-SiO2 adhesion and contiguous 1L yield.
    - Excessive bake temperature (>120 °C) or prolonged dwell transfers adhesive
      residue and degrades cleanliness; ``thermal_release`` loses tack sharply
      above ~120 °C.
    - Slow peel velocity (~1-4 mm/s), moderate uniform contact pressure
      (~12-18 N), and low cleanroom humidity (<30% RH) maximize intact 1L yield.
    """
    tape = str(params["tape_type"])
    cleaning = str(params["substrate_cleaning"])
    temp_c = float(params["bake_temp_c"])
    time_min = float(params["bake_time_min"])
    peel_v = float(params["peel_speed_mm_s"])
    pressure_n = float(params["contact_pressure_n"])
    humidity = float(params["humidity_pct"])

    # 1. Surface activation (primary driver)
    cleaning_adhesion = {
        "o2_plasma": 0.44,
        "uv_ozone": 0.12,
        "solvent_only": -0.34,
    }[cleaning]

    # 2. Tape mechanics & high-temperature thermal-release loss of tack
    tape_adhesion = {
        "nitto_blue": 0.11,
        "scotch_magic": 0.01,
        "thermal_release": -0.04,
    }[tape]
    if tape == "thermal_release":
        tape_adhesion -= 0.40 * _sigmoid((temp_c - 122.0) / 5.5)

    # 3. Post-contact annealing temperature & dwell-time interaction
    anneal_gate = 1.0 - math.exp(-time_min / 1.1)
    temp_peak = math.exp(-0.5 * ((temp_c - 105.0) / 25.0) ** 2)
    temp_adhesion = (0.34 * temp_peak - 0.10) * anneal_gate
    if cleaning == "o2_plasma":
        temp_adhesion += (
            0.14 * math.exp(-0.5 * ((temp_c - 105.0) / 22.0) ** 2) * anneal_gate
        )
    overbake_adhesion_penalty = -0.18 * max(0.0, (temp_c - 130.0) / 30.0) ** 1.4

    time_adhesion = 0.15 * math.exp(-0.5 * ((time_min - 3.5) / 2.8) ** 2) - 0.05
    if time_min > 9.0:
        time_adhesion -= 0.07 * ((time_min - 9.0) / 6.0)

    # 4. Controlled slow peel speed (primary driver against monolayer tearing)
    if peel_v < 1.5:
        peel_adhesion = 0.34 - 0.04 * (1.5 - peel_v)
    else:
        peel_adhesion = 0.34 * math.exp(-(peel_v - 1.5) / 9.5) - 0.24 * (
            (peel_v - 1.5) / 23.5
        )
    peel_adhesion -= 0.04

    # 5. Contact pressure bell curve centered near 15 N
    pressure_adhesion = 0.17 * math.exp(-0.5 * ((pressure_n - 15.0) / 6.0) ** 2) - 0.06

    # 6. Cleanroom relative humidity (monotonically degrades adhesion)
    humidity_adhesion = 0.18 - 0.38 * ((humidity - 15.0) / 50.0)

    adhesion_latent = (
        cleaning_adhesion
        + tape_adhesion
        + temp_adhesion
        + overbake_adhesion_penalty
        + time_adhesion
        + peel_adhesion
        + pressure_adhesion
        + humidity_adhesion
    )

    # Interior cleanliness (anchored to empirical Zenodo 1L cleanliness)
    tape_clean = {
        "nitto_blue": 0.045,
        "scotch_magic": -0.025,
        "thermal_release": -0.005,
    }[tape]
    cleaning_clean = {
        "o2_plasma": 0.030,
        "uv_ozone": 0.010,
        "solvent_only": -0.035,
    }[cleaning]
    overbake_clean = -0.22 * (max(0.0, (temp_c - 118.0) / 42.0) ** 1.25)
    if tape == "scotch_magic" and temp_c > 110.0:
        overbake_clean -= 0.07 * ((temp_c - 110.0) / 50.0)
    dwell_clean = (
        -0.09
        * max(0.0, (time_min - 6.5) / 8.5)
        * max(0.0, (temp_c - 50.0) / 110.0)
    )
    humidity_clean = -0.035 * ((humidity - 15.0) / 50.0)

    cleanliness_latent = float(
        np.clip(
            cal_cleanliness
            + 0.025
            + tape_clean
            + cleaning_clean
            + overbake_clean
            + dwell_clean
            + humidity_clean,
            0.35,
            0.96,
        )
    )
    return float(adhesion_latent), cleanliness_latent


def generate_simulated_exfoliation_logs(
    config: OptimizationConfig | None = None,
    calibration_csv: str | Path | Sequence[str | Path] | None = None,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate empirically calibrated simulated cleanroom exfoliation logs.

    Every generated row is explicitly tagged ``is_simulated=True`` and
    ``data_source="simulated_calibrated"`` for scientific transparency. Continuous
    parameters are sampled via deterministic Latin Hypercube Sampling (LHS) and
    categoricals are balanced across all choices so the full 7D cleanroom process
    space is well covered.

    Realistic stochastic cleanroom variability (crystal-to-crystal HOPG batch
    noise and per-flake cleavage variance) is included so 5-fold cross-validated
    surrogate accuracy reflects realistic experimental predictability
    (typically ``R^2`` in ``0.70-0.88`` rather than noiseless synthetic artifacts).

    Args:
        config: Optional :class:`OptimizationConfig`. Uses defaults if ``None``.
        calibration_csv: Optional path (or sequence of paths) to Zenodo flake
            statistics CSV(s) (e.g. ``train_flake_contrast_stats.csv`` and/or
            ``flake_catalog_contrast_gmm.csv``) used to anchor baseline ``1L``
            flake area and cleanliness distributions.
        save_path: Optional CSV destination path. Parent directories are created
            automatically if needed.

    Returns:
        Validated :class:`pandas.DataFrame` matching the full
        :class:`ChipYieldRecord` schema.
    """
    cfg = OptimizationConfig() if config is None else config
    if not isinstance(cfg, OptimizationConfig):
        raise ValueError(
            f"config must be an OptimizationConfig or None, got {type(cfg).__name__}."
        )

    cal_median_area, cal_cleanliness = _load_zenodo_calibration(calibration_csv)
    n_chips = cfg.n_simulated_chips
    rng = np.random.default_rng(cfg.seed)

    # Balanced shuffled categoricals
    cat_samples: dict[str, list[str]] = {}
    for col in CATEGORICAL_PARAMS:
        choices = list(EXFOLIATION_PARAM_SCHEMA[col]["choices"])
        repeated = [choices[i % len(choices)] for i in range(n_chips)]
        perm = rng.permutation(n_chips)
        cat_samples[col] = [repeated[int(idx)] for idx in perm]

    # Deterministic Latin Hypercube Sampling for the 5 continuous knobs
    num_samples: dict[str, np.ndarray] = {}
    bin_edges = np.linspace(0.0, 1.0, n_chips + 1)
    for col in NUMERIC_PARAMS:
        spec = EXFOLIATION_PARAM_SCHEMA[col]
        low = float(spec["low"])
        high = float(spec["high"])
        u = rng.uniform(bin_edges[:-1], bin_edges[1:])
        rng.shuffle(u)
        vals = low + u * (high - low)
        num_samples[col] = np.round(vals, 3)

    records: list[dict[str, Any]] = []
    for i in range(n_chips):
        params = {
            "tape_type": cat_samples["tape_type"][i],
            "substrate_cleaning": cat_samples["substrate_cleaning"][i],
            "bake_temp_c": float(num_samples["bake_temp_c"][i]),
            "bake_time_min": float(num_samples["bake_time_min"][i]),
            "peel_speed_mm_s": float(num_samples["peel_speed_mm_s"][i]),
            "contact_pressure_n": float(num_samples["contact_pressure_n"][i]),
            "humidity_pct": float(num_samples["humidity_pct"][i]),
        }

        adhesion_det, clean_det = _evaluate_cleanroom_physics(
            params, cal_cleanliness=cal_cleanliness
        )

        # Realistic cleanroom process jitter (crystal quality, tape tension, ambient)
        adhesion_noisy = adhesion_det + float(rng.normal(0.0, 0.085))
        clean_chip_shift = float(rng.normal(0.0, 0.016))
        n_frames_scanned = int(rng.integers(20, 31))

        # Expected monolayer count & per-flake area calibrated to Zenodo 1L stats.
        # Centered so typical recipes yield ~2-3 usable 1L (~0.50 yield_score) and
        # only genuinely optimal cleanroom conditions approach count_reference (6).
        mu_1l = 0.35 + 6.45 * _sigmoid(1.85 * adhesion_noisy - 0.55)
        monolayer_count = int(
            np.round(np.clip(rng.normal(mu_1l, 0.28 + 0.045 * mu_1l), 0.0, 12.0))
        )

        all_1l_areas: list[float] = []
        all_1l_clean: list[float] = []
        usable_1l_areas: list[float] = []
        usable_1l_clean: list[float] = []

        peel_area_bonus = 0.28 * math.exp(
            -max(0.0, params["peel_speed_mm_s"] - 1.5) / 8.5
        )
        area_scale = math.exp(0.50 * adhesion_noisy + peel_area_bonus - 0.12)
        for _ in range(monolayer_count):
            flake_area = float(
                np.clip(
                    cal_median_area
                    * area_scale
                    * math.exp(float(rng.normal(0.0, 0.22))),
                    20.0,
                    1500.0,
                )
            )
            flake_clean = float(
                np.clip(
                    clean_det + clean_chip_shift + float(rng.normal(0.0, 0.020)),
                    0.25,
                    0.98,
                )
            )
            all_1l_areas.append(flake_area)
            all_1l_clean.append(flake_clean)
            if (
                flake_area >= cfg.usable_min_area_um2
                and flake_clean >= cfg.usable_min_cleanliness
            ):
                usable_1l_areas.append(flake_area)
                usable_1l_clean.append(flake_clean)

        usable_monolayer_count = len(usable_1l_areas)
        total_1l_area_um2 = float(round(sum(all_1l_areas), 3))
        usable_1l_area_um2 = float(round(sum(usable_1l_areas), 3))
        max_1l_area_um2 = float(round(max(all_1l_areas), 3)) if all_1l_areas else 0.0

        if usable_1l_clean:
            mean_1l_cleanliness = float(round(float(np.mean(usable_1l_clean)), 5))
        elif all_1l_clean:
            mean_1l_cleanliness = float(round(float(np.mean(all_1l_clean)), 5))
        else:
            mean_1l_cleanliness = 0.0

        bilayer_count = int(
            max(0, round(rng.normal(1.2 + 0.75 * monolayer_count, 1.0)))
        )
        thick_other = int(rng.integers(2, 11))
        total_flakes = monolayer_count + bilayer_count + thick_other

        yield_score = compute_chip_yield_score(
            usable_1l_area_um2=usable_1l_area_um2,
            usable_monolayer_count=usable_monolayer_count,
            mean_1l_cleanliness=mean_1l_cleanliness,
            config=cfg,
        )

        rec = ChipYieldRecord(
            chip_id=f"sim_chip_{i + 1:04d}",
            data_source=_SIMULATED_DATA_SOURCE,
            is_simulated=True,
            n_frames_scanned=n_frames_scanned,
            tape_type=params["tape_type"],
            substrate_cleaning=params["substrate_cleaning"],
            bake_temp_c=params["bake_temp_c"],
            bake_time_min=params["bake_time_min"],
            peel_speed_mm_s=params["peel_speed_mm_s"],
            contact_pressure_n=params["contact_pressure_n"],
            humidity_pct=params["humidity_pct"],
            total_flakes=total_flakes,
            monolayer_count=monolayer_count,
            usable_monolayer_count=usable_monolayer_count,
            bilayer_count=bilayer_count,
            total_1l_area_um2=total_1l_area_um2,
            usable_1l_area_um2=usable_1l_area_um2,
            max_1l_area_um2=max_1l_area_um2,
            mean_1l_cleanliness=mean_1l_cleanliness,
            yield_score=round(yield_score, 6),
        )
        records.append(rec.to_dict())

    df = pd.DataFrame(records, columns=list(_CHIP_YIELD_COLUMNS))
    validated_df = validate_exfoliation_log_df(df, require_full_schema=True)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        validated_df.to_csv(out_path, index=False)

    return validated_df


# ---------------------------------------------------------------------------
# Leakage-Free Cross-Validated Tree Surrogate & Prediction
# ---------------------------------------------------------------------------


def _build_surrogate_pipeline(
    cfg: OptimizationConfig,
    *,
    random_state: int,
    n_train: int,
) -> Pipeline:
    """Construct an unfitted preprocessing + tree regressor pipeline."""
    categories = [
        list(EXFOLIATION_PARAM_SCHEMA[col]["choices"]) for col in CATEGORICAL_PARAMS
    ]
    ohe = OneHotEncoder(
        categories=categories,
        sparse_output=False,
        handle_unknown="error",
        dtype=np.float64,
    )
    prep = ColumnTransformer(
        transformers=[
            ("cat", ohe, list(CATEGORICAL_PARAMS)),
            ("num", "passthrough", list(NUMERIC_PARAMS)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    min_samples_leaf = 4 if n_train >= 30 else (2 if n_train >= 10 else 1)
    if cfg.model_type == "gradient_boosting":
        subsample = 0.80 if n_train >= 15 else 1.0
        model: GradientBoostingRegressor | RandomForestRegressor = (
            GradientBoostingRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                learning_rate=cfg.learning_rate,
                subsample=subsample,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            )
        )
    else:
        model = RandomForestRegressor(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1,
        )

    return Pipeline([("prep", prep), ("model", model)])


def fit_yield_surrogate(
    df: pd.DataFrame,
    config: OptimizationConfig | None = None,
) -> YieldSurrogateBundle:
    """Fit a leakage-free K-fold cross-validated tree surrogate for chip yield.

    Each CV fold constructs and fits a fresh ``ColumnTransformer`` + tree
    regressor strictly on that fold's training split so zero validation
    information leaks into preprocessing or model fitting. A full-data pipeline
    is also fitted for exact TreeExplainer SHAP attribution.

    Args:
        df: Validated exfoliation log DataFrame containing ``chip_id``, all 7
            exfoliation parameters, and ``yield_score``.
        config: Optional :class:`OptimizationConfig`. Uses defaults if ``None``.

    Returns:
        :class:`YieldSurrogateBundle` containing out-of-fold metrics, per-fold
        models for epistemic uncertainty estimation, and the full-data pipeline.

    Raises:
        ValueError: If ``df`` fails validation or has fewer rows than
            ``config.cv_folds``.
    """
    cfg = OptimizationConfig() if config is None else config
    if not isinstance(cfg, OptimizationConfig):
        raise ValueError(
            f"config must be an OptimizationConfig or None, got {type(cfg).__name__}."
        )

    validated = validate_exfoliation_log_df(df)
    n_samples = len(validated)
    if n_samples < cfg.cv_folds:
        raise ValueError(
            f"Cannot run {cfg.cv_folds}-fold cross-validation on {n_samples} rows; "
            f"need at least {cfg.cv_folds} chips."
        )

    X = validated.loc[:, list(EXFOLIATION_PARAM_NAMES)].reset_index(drop=True)
    y = validated["yield_score"].to_numpy(dtype=np.float64)

    kf = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    oof_preds = np.empty(n_samples, dtype=np.float64)
    fold_pipelines: list[Pipeline] = []
    fold_r2_scores: list[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y[val_idx]

        fold_pipe = _build_surrogate_pipeline(
            cfg,
            random_state=cfg.seed + fold_idx + 1,
            n_train=len(train_idx),
        )
        fold_pipe.fit(X_train, y_train)
        val_pred = np.clip(fold_pipe.predict(X_val), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        fold_pipelines.append(fold_pipe)

        if len(y_val) >= 2 and float(np.var(y_val)) > 1e-12:
            fold_r2 = float(r2_score(y_val, val_pred))
        else:
            fold_r2 = 0.0
        fold_r2_scores.append(fold_r2)

    cv_r2 = (
        float(r2_score(y, oof_preds)) if float(np.var(y)) > 1e-12 else 0.0
    )
    cv_mae = float(mean_absolute_error(y, oof_preds))
    cv_rmse = float(math.sqrt(mean_squared_error(y, oof_preds)))

    full_pipeline = _build_surrogate_pipeline(
        cfg,
        random_state=cfg.seed,
        n_train=n_samples,
    )
    full_pipeline.fit(X, y)
    full_preds = np.clip(full_pipeline.predict(X), 0.0, 1.0)
    train_r2 = (
        float(r2_score(y, full_preds)) if float(np.var(y)) > 1e-12 else 0.0
    )

    transformed_names = tuple(
        str(name) for name in full_pipeline.named_steps["prep"].get_feature_names_out()
    )

    best_idx = int(np.argmax(y))
    baseline_mean = float(np.mean(y))
    baseline_std = float(np.std(y, ddof=1)) if n_samples > 1 else 0.0
    baseline_best = float(y[best_idx])
    baseline_best_recipe = validate_exfoliation_params(X.iloc[best_idx].to_dict())

    is_sim = (
        bool(validated["is_simulated"].any())
        if "is_simulated" in validated.columns
        else False
    )
    data_sources = (
        tuple(sorted(set(validated["data_source"].astype(str).tolist())))
        if "data_source" in validated.columns
        else ("user_supplied",)
    )

    return YieldSurrogateBundle(
        config=cfg,
        model_type=cfg.model_type,
        feature_names=EXFOLIATION_PARAM_NAMES,
        transformed_feature_names=transformed_names,
        categorical_features=CATEGORICAL_PARAMS,
        numeric_features=NUMERIC_PARAMS,
        full_pipeline=full_pipeline,
        fold_pipelines=tuple(fold_pipelines),
        cv_r2=cv_r2,
        cv_mae=cv_mae,
        cv_rmse=cv_rmse,
        fold_r2_scores=tuple(fold_r2_scores),
        oof_predictions=oof_preds,
        train_r2=train_r2,
        n_samples=n_samples,
        is_simulated_data=is_sim,
        data_sources=data_sources,
        baseline_mean_yield=baseline_mean,
        baseline_std_yield=baseline_std,
        baseline_best_yield=baseline_best,
        baseline_best_recipe=baseline_best_recipe,
    )


def predict_recipe_batch(
    surrogate: YieldSurrogateBundle,
    recipes_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict yield mean and epistemic std across CV fold models for a batch.

    Each CV fold pipeline's raw prediction is clamped to the physical yield range
    ``[0.0, 1.0]``. Returns ``(mean_preds, std_preds)`` computed across the
    ``K`` cross-validation fold models (sample std with ``ddof=1`` when
    ``K > 1``), providing a calibrated epistemic uncertainty estimate.

    Args:
        surrogate: Fitted :class:`YieldSurrogateBundle`.
        recipes_df: DataFrame containing all 7 columns in
            :data:`EXFOLIATION_PARAM_NAMES` (extra columns are ignored).

    Returns:
        Tuple ``(mean_preds, std_preds)`` of 1D ``float64`` NumPy arrays of
        length ``len(recipes_df)``, with ``mean_preds`` in ``[0, 1]`` and
        ``std_preds >= 0``.
    """
    if not isinstance(surrogate, YieldSurrogateBundle):
        raise ValueError(
            "surrogate must be a YieldSurrogateBundle, "
            f"got {type(surrogate).__name__}."
        )
    validated = _validate_feature_df(recipes_df)
    X_batch = validated.loc[:, list(EXFOLIATION_PARAM_NAMES)].reset_index(drop=True)

    fold_preds = np.vstack(
        [
            np.clip(
                np.asarray(pipe.predict(X_batch), dtype=np.float64),
                0.0,
                1.0,
            )
            for pipe in surrogate.fold_pipelines
        ]
    )
    mean_preds = np.mean(fold_preds, axis=0)
    ddof = 1 if fold_preds.shape[0] > 1 else 0
    std_preds = np.std(fold_preds, axis=0, ddof=ddof)
    return mean_preds, std_preds


def predict_recipe_yield(
    surrogate: YieldSurrogateBundle,
    params: Mapping[str, Any],
) -> tuple[float, float]:
    """Predict expected yield score and CV-fold epistemic uncertainty for one recipe.

    Each CV fold model prediction is clamped to ``[0.0, 1.0]`` before computing
    the ensemble mean and sample standard deviation (``ddof=1``) across folds.

    Args:
        surrogate: Fitted :class:`YieldSurrogateBundle`.
        params: Mapping containing all 7 cleanroom parameters.

    Returns:
        Tuple ``(mean_yield, std_yield)`` with ``mean_yield`` in ``[0.0, 1.0]``
        and ``std_yield >= 0.0``.
    """
    if not isinstance(surrogate, YieldSurrogateBundle):
        raise ValueError(
            "surrogate must be a YieldSurrogateBundle, "
            f"got {type(surrogate).__name__}."
        )
    clean_params = validate_exfoliation_params(params)
    one_row_df = pd.DataFrame([clean_params], columns=list(EXFOLIATION_PARAM_NAMES))
    means, stds = predict_recipe_batch(surrogate, one_row_df)
    return float(means[0]), float(stds[0])


# ---------------------------------------------------------------------------
# Grouped TreeExplainer SHAP Attribution
# ---------------------------------------------------------------------------


def _build_transformed_feature_groups(
    transformed_names: Sequence[str],
) -> dict[str, list[int]]:
    """Map each of the 7 cleanroom parameters to its transformed column indices."""
    groups: dict[str, list[int]] = {name: [] for name in EXFOLIATION_PARAM_NAMES}
    assigned: set[int] = set()

    for idx, col_name in enumerate(transformed_names):
        matched_param: str | None = None
        for cat_param in CATEGORICAL_PARAMS:
            if col_name.startswith(f"cat__{cat_param}_"):
                matched_param = cat_param
                break
        if matched_param is None:
            for num_param in NUMERIC_PARAMS:
                if col_name == f"num__{num_param}":
                    matched_param = num_param
                    break
        if matched_param is None:
            raise ValueError(
                f"Unable to map transformed feature '{col_name}' back to a "
                f"canonical exfoliation parameter."
            )
        groups[matched_param].append(idx)
        assigned.add(idx)

    if len(assigned) != len(transformed_names):
        raise ValueError("Transformed feature grouping does not partition all columns.")
    empty_groups = [k for k, idxs in groups.items() if not idxs]
    if empty_groups:
        raise ValueError(
            f"Missing transformed columns for parameter(s): {empty_groups}."
        )
    return groups


def compute_shap_importance(
    surrogate: YieldSurrogateBundle,
    df: pd.DataFrame,
) -> ShapSummary:
    """Compute exact TreeExplainer SHAP values additively grouped to 7 parameters.

    Applies :class:`shap.TreeExplainer` to the full-data tree regressor over the
    one-hot + numeric transformed design matrix, then sums signed SHAP values
    within each categorical parameter's one-hot block so that exact additivity is
    preserved:

    ``expected_value + sum_p grouped_shap_values[i, p] == full_model_pred[i]``

    Args:
        surrogate: Fitted :class:`YieldSurrogateBundle`.
        df: DataFrame containing all 7 cleanroom parameter columns.

    Returns:
        :class:`ShapSummary` preserving ``expected_value``, ``raw_shap_values``,
        ``grouped_shap_values``, ``mean_abs_shap``, ``ranked_features``, and
        ``max_additivity_error``.
    """
    if not isinstance(surrogate, YieldSurrogateBundle):
        raise ValueError(
            "surrogate must be a YieldSurrogateBundle, "
            f"got {type(surrogate).__name__}."
        )
    validated = _validate_feature_df(df)
    X = validated.loc[:, list(EXFOLIATION_PARAM_NAMES)].reset_index(drop=True)

    prep = surrogate.full_pipeline.named_steps["prep"]
    model = surrogate.full_pipeline.named_steps["model"]
    X_trans = np.asarray(prep.transform(X), dtype=np.float64)

    explainer = shap.TreeExplainer(model)
    raw_shap = np.asarray(explainer.shap_values(X_trans), dtype=np.float64)
    if raw_shap.ndim == 1:
        raw_shap = raw_shap.reshape(1, -1)
    if raw_shap.shape != X_trans.shape:
        raise RuntimeError(
            f"Unexpected SHAP array shape {raw_shap.shape}; expected {X_trans.shape}."
        )

    exp_arr = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    expected_value = float(exp_arr[0])

    groups = _build_transformed_feature_groups(surrogate.transformed_feature_names)
    n_samples = X_trans.shape[0]
    grouped_shap = np.zeros(
        (n_samples, len(EXFOLIATION_PARAM_NAMES)), dtype=np.float64
    )
    for p_idx, param_name in enumerate(EXFOLIATION_PARAM_NAMES):
        grouped_shap[:, p_idx] = raw_shap[:, groups[param_name]].sum(axis=1)

    model_preds = np.asarray(model.predict(X_trans), dtype=np.float64)
    reconstructed = expected_value + grouped_shap.sum(axis=1)
    max_additivity_error = float(np.max(np.abs(reconstructed - model_preds)))

    raw_mean_abs = {
        param_name: float(np.mean(np.abs(grouped_shap[:, p_idx])))
        for p_idx, param_name in enumerate(EXFOLIATION_PARAM_NAMES)
    }
    ranked_items = sorted(
        raw_mean_abs.items(), key=lambda kv: (-kv[1], kv[0])
    )
    mean_abs_shap = {k: v for k, v in ranked_items}
    ranked_features = tuple(k for k, _ in ranked_items)

    return ShapSummary(
        expected_value=expected_value,
        feature_names=EXFOLIATION_PARAM_NAMES,
        transformed_feature_names=surrogate.transformed_feature_names,
        raw_shap_values=raw_shap,
        grouped_shap_values=grouped_shap,
        mean_abs_shap=mean_abs_shap,
        ranked_features=ranked_features,
        max_additivity_error=max_additivity_error,
        n_samples=n_samples,
    )


# ---------------------------------------------------------------------------
# Deterministic Optuna TPE Bayesian Recipe Optimization
# ---------------------------------------------------------------------------


def _recipe_normalized_distance(
    recipe_a: Mapping[str, Any],
    recipe_b: Mapping[str, Any],
) -> float:
    """Compute Gower-style normalized distance in ``[0, 1]`` between two recipes."""
    total = 0.0
    for name in EXFOLIATION_PARAM_NAMES:
        spec = EXFOLIATION_PARAM_SCHEMA[name]
        if spec["type"] == "categorical":
            total += 0.0 if recipe_a[name] == recipe_b[name] else 1.0
        else:
            span = float(spec["high"]) - float(spec["low"])
            total += abs(float(recipe_a[name]) - float(recipe_b[name])) / span
    return total / float(len(EXFOLIATION_PARAM_NAMES))


def _select_diverse_top_recipes(
    trial_df: pd.DataFrame,
    *,
    top_n: int,
    min_distance: float = _DEFAULT_DIVERSITY_MIN_DISTANCE,
) -> list[dict[str, Any]]:
    """Select up to ``top_n`` diverse high-scoring recipes without near-duplicates."""
    ordered = trial_df.sort_values(
        by=["objective_value", "predicted_yield_mean", "trial_number"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    selected_indices: list[int] = []
    selected_recipes: list[dict[str, Any]] = []

    # First pass: greedy selection enforcing minimum Gower distance
    for idx in range(len(ordered)):
        if len(selected_indices) >= top_n:
            break
        row = ordered.iloc[idx]
        candidate = {name: row[name] for name in EXFOLIATION_PARAM_NAMES}
        if all(
            _recipe_normalized_distance(candidate, prev) >= min_distance
            for prev in selected_recipes
        ):
            selected_indices.append(idx)
            selected_recipes.append(candidate)

    # Fallback pass if n_trials is small: fill remaining slots by max min-distance
    target_count = min(top_n, len(ordered))
    remaining = [idx for idx in range(len(ordered)) if idx not in selected_indices]
    while len(selected_indices) < target_count and remaining:
        best_rem_idx = max(
            remaining,
            key=lambda idx: (
                min(
                    _recipe_normalized_distance(
                        {
                            name: ordered.iloc[idx][name]
                            for name in EXFOLIATION_PARAM_NAMES
                        },
                        prev,
                    )
                    for prev in selected_recipes
                ),
                float(ordered.iloc[idx]["objective_value"]),
                -int(ordered.iloc[idx]["trial_number"]),
            ),
        )
        selected_indices.append(best_rem_idx)
        selected_recipes.append(
            {
                name: ordered.iloc[best_rem_idx][name]
                for name in EXFOLIATION_PARAM_NAMES
            }
        )
        remaining.remove(best_rem_idx)

    # Sort selected diverse recipes by descending objective for clean ranking
    selected_indices.sort(
        key=lambda idx: (
            -float(ordered.iloc[idx]["objective_value"]),
            -float(ordered.iloc[idx]["predicted_yield_mean"]),
            int(ordered.iloc[idx]["trial_number"]),
        )
    )

    top_recipes: list[dict[str, Any]] = []
    for rank_idx, row_idx in enumerate(selected_indices, start=1):
        row = ordered.iloc[row_idx]
        entry: dict[str, Any] = {
            "rank": rank_idx,
            "trial_number": int(row["trial_number"]),
            "tape_type": str(row["tape_type"]),
            "substrate_cleaning": str(row["substrate_cleaning"]),
            "bake_temp_c": float(row["bake_temp_c"]),
            "bake_time_min": float(row["bake_time_min"]),
            "peel_speed_mm_s": float(row["peel_speed_mm_s"]),
            "contact_pressure_n": float(row["contact_pressure_n"]),
            "humidity_pct": float(row["humidity_pct"]),
            "predicted_yield_mean": float(row["predicted_yield_mean"]),
            "predicted_yield_std": float(row["predicted_yield_std"]),
            "objective_value": float(row["objective_value"]),
        }
        top_recipes.append(entry)
    return top_recipes


def run_bayesian_recipe_optimization(
    surrogate: YieldSurrogateBundle,
    df: pd.DataFrame,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Optimize cleanroom exfoliation recipes via deterministic Optuna TPE search.

    Maximizes the upper-confidence acquisition function
    ``mean_pred + exploration_beta * std_pred`` over
    :data:`EXFOLIATION_PARAM_SCHEMA`, where ``mean_pred`` and ``std_pred`` are
    computed across the surrogate's CV fold models.

    Args:
        surrogate: Fitted :class:`YieldSurrogateBundle`.
        df: Validated exfoliation log DataFrame providing the observed baseline.
        config: Optional :class:`OptimizationConfig`. Defaults to
            ``surrogate.config`` when ``None``.

    Returns:
        :class:`OptimizationResult` containing the best recipe, diverse Top-N
        recipes (mean ± std), full trial history DataFrame, and lift metrics
        versus observed baseline mean and best chip.
    """
    if not isinstance(surrogate, YieldSurrogateBundle):
        raise ValueError(
            "surrogate must be a YieldSurrogateBundle, "
            f"got {type(surrogate).__name__}."
        )
    cfg = surrogate.config if config is None else config
    if not isinstance(cfg, OptimizationConfig):
        raise ValueError(
            f"config must be an OptimizationConfig or None, got {type(cfg).__name__}."
        )

    validated_df = validate_exfoliation_log_df(df)
    baseline_y = validated_df["yield_score"].to_numpy(dtype=np.float64)
    baseline_mean = float(np.mean(baseline_y))
    baseline_best = float(np.max(baseline_y))

    prev_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        sampler = optuna.samplers.TPESampler(seed=cfg.optuna_seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def _objective(trial: optuna.Trial) -> float:
            recipe: dict[str, Any] = {}
            for name in EXFOLIATION_PARAM_NAMES:
                spec = EXFOLIATION_PARAM_SCHEMA[name]
                if spec["type"] == "categorical":
                    recipe[name] = trial.suggest_categorical(
                        name, list(spec["choices"])
                    )
                else:
                    recipe[name] = float(
                        trial.suggest_float(
                            name, float(spec["low"]), float(spec["high"])
                        )
                    )
            mean_pred, std_pred = predict_recipe_yield(surrogate, recipe)
            acq_value = float(mean_pred + cfg.exploration_beta * std_pred)
            trial.set_user_attr("predicted_yield_mean", mean_pred)
            trial.set_user_attr("predicted_yield_std", std_pred)
            return acq_value

        study.optimize(_objective, n_trials=cfg.n_trials, show_progress_bar=False)
    finally:
        optuna.logging.set_verbosity(prev_verbosity)

    rows: list[dict[str, Any]] = []
    running_best_yield = -math.inf
    running_best_obj = -math.inf
    for trial in study.trials:
        if trial.value is None:
            continue
        mean_pred = float(trial.user_attrs["predicted_yield_mean"])
        std_pred = float(trial.user_attrs["predicted_yield_std"])
        obj_val = float(trial.value)
        running_best_yield = max(running_best_yield, mean_pred)
        running_best_obj = max(running_best_obj, obj_val)
        rows.append(
            {
                "trial_number": int(trial.number),
                "tape_type": str(trial.params["tape_type"]),
                "substrate_cleaning": str(trial.params["substrate_cleaning"]),
                "bake_temp_c": float(trial.params["bake_temp_c"]),
                "bake_time_min": float(trial.params["bake_time_min"]),
                "peel_speed_mm_s": float(trial.params["peel_speed_mm_s"]),
                "contact_pressure_n": float(trial.params["contact_pressure_n"]),
                "humidity_pct": float(trial.params["humidity_pct"]),
                "predicted_yield_mean": mean_pred,
                "predicted_yield_std": std_pred,
                "objective_value": obj_val,
                "running_best_yield": float(running_best_yield),
                "running_best_objective": float(running_best_obj),
            }
        )

    trial_history = pd.DataFrame(rows)
    top_recipes = _select_diverse_top_recipes(
        trial_history,
        top_n=cfg.top_n_recipes,
    )

    best_entry = top_recipes[0]
    best_recipe = {name: best_entry[name] for name in EXFOLIATION_PARAM_NAMES}
    best_pred_yield = float(best_entry["predicted_yield_mean"])
    best_pred_std = float(best_entry["predicted_yield_std"])

    lift_mean = best_pred_yield - baseline_mean
    lift_mean_pct = (
        100.0 * lift_mean / baseline_mean if baseline_mean > 1e-12 else 0.0
    )
    lift_best = best_pred_yield - baseline_best
    lift_best_pct = (
        100.0 * lift_best / baseline_best if baseline_best > 1e-12 else 0.0
    )

    return OptimizationResult(
        best_recipe=best_recipe,
        best_predicted_yield=best_pred_yield,
        best_predicted_std=best_pred_std,
        top_recipes=top_recipes,
        trial_history=trial_history,
        baseline_mean_yield=baseline_mean,
        baseline_best_yield=baseline_best,
        lift_vs_baseline_mean=float(lift_mean),
        lift_vs_baseline_mean_pct=float(lift_mean_pct),
        lift_vs_baseline_best=float(lift_best),
        lift_vs_baseline_best_pct=float(lift_best_pct),
        n_trials=cfg.n_trials,
        exploration_beta=float(cfg.exploration_beta),
        seed=int(cfg.optuna_seed),
    )


# ---------------------------------------------------------------------------
# Strictly Finite JSON Report Exporter
# ---------------------------------------------------------------------------


def export_optimization_report(
    surrogate: YieldSurrogateBundle,
    shap_summary: ShapSummary,
    opt_result: OptimizationResult,
    output_path: str | Path,
) -> Path:
    """Export surrogate metrics, grouped SHAP rankings, and Optuna recipes to JSON.

    All numerical entries are validated for strict finiteness and serialized with
    ``allow_nan=False`` so downstream notebooks, web apps, and reports never
    encounter ``NaN`` or ``Infinity``.

    Args:
        surrogate: Fitted :class:`YieldSurrogateBundle`.
        shap_summary: Computed :class:`ShapSummary`.
        opt_result: Computed :class:`OptimizationResult`.
        output_path: Destination JSON file path.

    Returns:
        Resolved :class:`pathlib.Path` of the written JSON file.
    """
    if not isinstance(surrogate, YieldSurrogateBundle):
        raise ValueError(
            "surrogate must be a YieldSurrogateBundle, "
            f"got {type(surrogate).__name__}."
        )
    if not isinstance(shap_summary, ShapSummary):
        raise ValueError(
            "shap_summary must be a ShapSummary, "
            f"got {type(shap_summary).__name__}."
        )
    if not isinstance(opt_result, OptimizationResult):
        raise ValueError(
            "opt_result must be an OptimizationResult, "
            f"got {type(opt_result).__name__}."
        )

    provenance_note = (
        "Simulated cleanroom exfoliation logs calibrated to empirical Zenodo "
        "2DMatGMM (10.5281/zenodo.8042835) monolayer distributions; schema is "
        "drop-in compatible with real cleanroom experiment logs."
        if surrogate.is_simulated_data
        else "Fitted on user-supplied cleanroom experimental exfoliation logs."
    )

    payload: dict[str, Any] = {
        "provenance": {
            "is_simulated": bool(surrogate.is_simulated_data),
            "data_sources": list(surrogate.data_sources),
            "n_chips": int(surrogate.n_samples),
            "scientific_note": provenance_note,
        },
        "config": surrogate.config.to_dict(),
        "parameter_schema": EXFOLIATION_PARAM_SCHEMA,
        "surrogate_metrics": {
            "model_type": str(surrogate.model_type),
            "cv_folds": int(surrogate.config.cv_folds),
            "cv_r2": float(surrogate.cv_r2),
            "cv_mae": float(surrogate.cv_mae),
            "cv_rmse": float(surrogate.cv_rmse),
            "fold_r2_scores": [float(s) for s in surrogate.fold_r2_scores],
            "train_r2": float(surrogate.train_r2),
            "baseline_mean_yield": float(surrogate.baseline_mean_yield),
            "baseline_std_yield": float(surrogate.baseline_std_yield),
            "baseline_best_yield": float(surrogate.baseline_best_yield),
            "baseline_best_recipe": dict(surrogate.baseline_best_recipe),
        },
        "shap_importance": shap_summary.to_dict(),
        "optimization": {
            "n_trials": int(opt_result.n_trials),
            "exploration_beta": float(opt_result.exploration_beta),
            "seed": int(opt_result.seed),
            "best_recipe": dict(opt_result.best_recipe),
            "best_predicted_yield": float(opt_result.best_predicted_yield),
            "best_predicted_std": float(opt_result.best_predicted_std),
            "baseline_mean_yield": float(opt_result.baseline_mean_yield),
            "baseline_best_yield": float(opt_result.baseline_best_yield),
            "lift_vs_baseline_mean": float(opt_result.lift_vs_baseline_mean),
            "lift_vs_baseline_mean_pct": float(opt_result.lift_vs_baseline_mean_pct),
            "lift_vs_baseline_best": float(opt_result.lift_vs_baseline_best),
            "lift_vs_baseline_best_pct": float(opt_result.lift_vs_baseline_best_pct),
            "top_recipes": list(opt_result.top_recipes),
        },
    }

    sanitized = _sanitize_json_value(payload, path="optimization_report")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(sanitized, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path
