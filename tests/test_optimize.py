"""Comprehensive, fast unit tests for exfoliation yield optimization (Step 5)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from graphene_pipeline.analyze import FlakeRecord, flakes_to_dataframe
from graphene_pipeline.optimize import (
    CATEGORICAL_PARAMS,
    EXFOLIATION_PARAM_NAMES,
    EXFOLIATION_PARAM_SCHEMA,
    NUMERIC_PARAMS,
    ChipYieldRecord,
    OptimizationConfig,
    OptimizationResult,
    ShapSummary,
    YieldSurrogateBundle,
    aggregate_chip_yield,
    compute_chip_yield_score,
    compute_shap_importance,
    export_optimization_report,
    fit_yield_surrogate,
    generate_simulated_exfoliation_logs,
    load_exfoliation_log_csv,
    predict_recipe_batch,
    predict_recipe_yield,
    run_bayesian_recipe_optimization,
    validate_exfoliation_log_df,
    validate_exfoliation_params,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Shared Helpers & Module-Scoped Fixtures (keeps full suite < 5s)
# ---------------------------------------------------------------------------


def _default_recipe(**overrides: Any) -> dict[str, Any]:
    """Return a valid 7-parameter cleanroom recipe with optional overrides."""
    recipe = {
        name: EXFOLIATION_PARAM_SCHEMA[name]["default"]
        for name in EXFOLIATION_PARAM_NAMES
    }
    recipe.update(overrides)
    return recipe


def _make_flake_record(**overrides: Any) -> FlakeRecord:
    """Build a valid Step 4 FlakeRecord for chip yield aggregation tests."""
    base: dict[str, Any] = {
        "flake_id": "img01_c1_001",
        "image_id": "img01",
        "model_name": "contrast_gmm",
        "class_id": 1,
        "layer_label": "1L_monolayer",
        "area_px": 1000,
        "area_um2": 150.0,
        "major_axis_um": 14.0,
        "minor_axis_um": 12.0,
        "aspect_ratio": 1.1667,
        "solidity": 0.94,
        "extent": 0.82,
        "circularity": 0.80,
        "centroid_x_px": 100.0,
        "centroid_y_px": 100.0,
        "bbox_r0": 80,
        "bbox_c0": 80,
        "bbox_r1": 120,
        "bbox_c1": 120,
        "touches_border": False,
        "contrast_r": 0.13,
        "contrast_g": 0.14,
        "contrast_b": 0.08,
        "contrast_r_std": 0.012,
        "contrast_g_std": 0.011,
        "contrast_b_std": 0.009,
        "bg_r": 55.0,
        "bg_g": 98.0,
        "bg_b": 125.0,
        "substrate_regime": "blue_teal",
        "confidence": 0.92,
        "predictive_entropy": None,
        "interior_contrast_std": 0.010,
        "residue_pixel_frac": 0.0,
        "cleanliness_score": 0.86,
        "shape_score": 0.92,
        "area_score": 0.65,
        "raman_priority_score": 0.85,
        "recommended_check": "Raman (2D/G ratio)",
        "verification_reason": "Clean 1L",
        "rank": None,
    }
    base.update(overrides)
    return FlakeRecord(**base)


@pytest.fixture(scope="module")
def default_config() -> OptimizationConfig:
    """Load the repository's default.yaml optimization configuration."""
    yaml_path = REPO_ROOT / "configs" / "default.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    return OptimizationConfig.from_dict(raw)


@pytest.fixture(scope="module")
def default_sim_df(default_config: OptimizationConfig) -> pd.DataFrame:
    """Generate the canonical 120-chip simulated cleanroom dataset once."""
    return generate_simulated_exfoliation_logs(default_config)


@pytest.fixture(scope="module")
def default_gbr_surrogate(
    default_sim_df: pd.DataFrame,
    default_config: OptimizationConfig,
) -> YieldSurrogateBundle:
    """Fit the canonical 5-fold CV GradientBoosting surrogate once."""
    return fit_yield_surrogate(default_sim_df, default_config)


# ---------------------------------------------------------------------------
# 1. Schema & Parameter Validation
# ---------------------------------------------------------------------------


def test_schema_structure_and_defaults() -> None:
    assert len(EXFOLIATION_PARAM_NAMES) == 7
    assert CATEGORICAL_PARAMS == ("tape_type", "substrate_cleaning")
    assert len(NUMERIC_PARAMS) == 5
    validated = validate_exfoliation_params(_default_recipe())
    assert tuple(validated.keys()) == EXFOLIATION_PARAM_NAMES


def test_validate_exfoliation_params_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="mapping"):
        validate_exfoliation_params(["not", "a", "dict"])  # type: ignore[arg-type]

    missing_one = _default_recipe()
    del missing_one["peel_speed_mm_s"]
    with pytest.raises(ValueError, match="Missing"):
        validate_exfoliation_params(missing_one)

    with pytest.raises(ValueError, match="Unknown"):
        validate_exfoliation_params(_default_recipe(extra_knob=1.0))

    # allow_extra=True drops extra fields cleanly
    cleaned = validate_exfoliation_params(_default_recipe(extra_knob=1.0), allow_extra=True)
    assert "extra_knob" not in cleaned

    # Unknown category & non-string category
    with pytest.raises(ValueError, match="tape_type"):
        validate_exfoliation_params(_default_recipe(tape_type="kapton"))
    with pytest.raises(ValueError, match="substrate_cleaning"):
        validate_exfoliation_params(_default_recipe(substrate_cleaning=123))

    # Booleans, NaN, Inf, and out-of-bounds numerics
    for bad_val in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            validate_exfoliation_params(_default_recipe(bake_temp_c=bad_val))

    with pytest.raises(ValueError, match="bake_temp_c"):
        validate_exfoliation_params(_default_recipe(bake_temp_c=24.9))
    with pytest.raises(ValueError, match="bake_temp_c"):
        validate_exfoliation_params(_default_recipe(bake_temp_c=160.1))
    with pytest.raises(ValueError, match="humidity_pct"):
        validate_exfoliation_params(_default_recipe(humidity_pct=70.0))


# ---------------------------------------------------------------------------
# 2. OptimizationConfig Validation
# ---------------------------------------------------------------------------


def test_optimization_config_from_default_yaml_and_roundtrip(
    default_config: OptimizationConfig,
) -> None:
    assert default_config.is_simulated is True
    assert default_config.n_simulated_chips == 120
    assert default_config.seed == 42
    assert default_config.usable_min_area_um2 == pytest.approx(50.0)
    assert default_config.usable_min_cleanliness == pytest.approx(0.65)
    assert default_config.area_reference_um2 == pytest.approx(2000.0)
    assert default_config.count_reference == 6
    assert default_config.weight_usable_1l_area == pytest.approx(0.45)
    assert default_config.weight_monolayer_count == pytest.approx(0.30)
    assert default_config.weight_mean_cleanliness == pytest.approx(0.25)
    assert default_config.model_type == "gradient_boosting"
    assert default_config.cv_folds == 5
    assert default_config.n_trials == 80
    assert default_config.top_n_recipes == 5
    assert default_config.exploration_beta == pytest.approx(0.0)

    roundtrip = OptimizationConfig.from_dict(default_config.to_dict())
    assert roundtrip == default_config


def test_optimization_config_flat_and_nested_validation() -> None:
    cfg = OptimizationConfig.from_dict(
        {
            "seed": 7,
            "n_simulated_chips": 40,
            "yield_weights": {
                "usable_1l_area": 0.5,
                "monolayer_count": 0.3,
                "mean_cleanliness": 0.2,
            },
            "surrogate": {"model_type": "random_forest", "cv_folds": 3, "n_estimators": 20},
            "optuna": {"n_trials": 15, "top_n_recipes": 3, "exploration_beta": 0.5},
        }
    )
    assert cfg.seed == 7
    assert cfg.optuna_seed == 7  # inherited cleanly from seed
    assert cfg.model_type == "random_forest"
    assert cfg.exploration_beta == pytest.approx(0.5)

    # Reject bad types, bools, NaN/Inf, zero-sum weights, unknown keys
    with pytest.raises(ValueError):
        OptimizationConfig(is_simulated=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OptimizationConfig(n_simulated_chips=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OptimizationConfig(seed=np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OptimizationConfig(usable_min_area_um2=float("nan"))
    with pytest.raises(ValueError):
        OptimizationConfig(learning_rate=float("inf"))
    with pytest.raises(ValueError):
        OptimizationConfig(
            weight_usable_1l_area=0.0,
            weight_monolayer_count=0.0,
            weight_mean_cleanliness=0.0,
        )
    with pytest.raises(ValueError):
        OptimizationConfig(model_type="xgboost")
    with pytest.raises(ValueError):
        OptimizationConfig(cv_folds=1)
    with pytest.raises(ValueError):
        OptimizationConfig(exploration_beta=-0.1)
    with pytest.raises(ValueError, match="Unknown key"):
        OptimizationConfig.from_dict({"yield_weights": {"typo_weight": 0.5}})
    with pytest.raises(ValueError, match="optimization section must be a mapping"):
        OptimizationConfig.from_dict({"optimization": "bad"})
    with pytest.raises(ValueError):
        OptimizationConfig(usable_min_area_um2=np.complex128(1.0 + 2.0j))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Yield Scoring & ChipYieldRecord
# ---------------------------------------------------------------------------


def test_compute_chip_yield_score_properties_and_validation() -> None:
    cfg = OptimizationConfig()

    # Zero usable monolayers or zero area always yields 0.0
    assert compute_chip_yield_score(0.0, 0, 0.9, cfg) == 0.0
    assert compute_chip_yield_score(500.0, 0, 0.9, cfg) == 0.0
    assert compute_chip_yield_score(0.0, 3, 0.9, cfg) == 0.0

    # Strict monotonicity in area, count, and cleanliness
    s_low = compute_chip_yield_score(100.0, 1, 0.70, cfg)
    s_more_area = compute_chip_yield_score(600.0, 1, 0.70, cfg)
    s_more_count = compute_chip_yield_score(600.0, 4, 0.70, cfg)
    s_cleaner = compute_chip_yield_score(600.0, 4, 0.92, cfg)
    s_sat = compute_chip_yield_score(5000.0, 12, 1.0, cfg)

    assert 0.0 < s_low < s_more_area < s_more_count < s_cleaner <= s_sat <= 1.0
    assert s_sat == pytest.approx(1.0)

    # Weight scaling invariance
    scaled_cfg = OptimizationConfig(
        weight_usable_1l_area=4.5,
        weight_monolayer_count=3.0,
        weight_mean_cleanliness=2.5,
    )
    assert compute_chip_yield_score(450.0, 3, 0.84, cfg) == pytest.approx(
        compute_chip_yield_score(450.0, 3, 0.84, scaled_cfg)
    )

    # Strict input rejection (bools, NaN/Inf, out-of-bounds)
    with pytest.raises(ValueError):
        compute_chip_yield_score(True, 2, 0.8, cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_chip_yield_score(100.0, np.bool_(True), 0.8, cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_chip_yield_score(float("nan"), 2, 0.8, cfg)
    with pytest.raises(ValueError):
        compute_chip_yield_score(100.0, 2, 1.2, cfg)


def test_chip_yield_record_validation() -> None:
    params = _default_recipe()
    rec = ChipYieldRecord(
        chip_id="chip_01",
        data_source="cleanroom_experiment",
        is_simulated=False,
        n_frames_scanned=10,
        **params,
        total_flakes=5,
        monolayer_count=2,
        usable_monolayer_count=1,
        bilayer_count=2,
        total_1l_area_um2=220.0,
        usable_1l_area_um2=180.0,
        max_1l_area_um2=180.0,
        mean_1l_cleanliness=0.88,
        yield_score=0.52,
    )
    d = rec.to_dict()
    assert json.loads(json.dumps(d, allow_nan=False))["chip_id"] == "chip_01"

    with pytest.raises(ValueError, match="usable_monolayer_count"):
        replace(rec, usable_monolayer_count=3)
    with pytest.raises(ValueError, match="usable_1l_area_um2"):
        replace(rec, usable_1l_area_um2=300.0)
    with pytest.raises(ValueError, match="is_simulated"):
        replace(rec, is_simulated=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Real-Lab Aggregation from Step 4 FlakeRecord & DataFrame
# ---------------------------------------------------------------------------


def test_aggregate_chip_yield_records_and_dataframe_parity() -> None:
    cfg = OptimizationConfig(usable_min_area_um2=50.0, usable_min_cleanliness=0.65)
    params = _default_recipe()
    flakes = [
        _make_flake_record(
            flake_id="f1", image_id="img1", class_id=1, area_um2=180.0, cleanliness_score=0.88
        ),
        _make_flake_record(
            flake_id="f2", image_id="img2", class_id=1, area_um2=220.0, cleanliness_score=0.80
        ),
        # Unusable: too small
        _make_flake_record(
            flake_id="f3", image_id="img2", class_id=1, area_um2=35.0, cleanliness_score=0.90
        ),
        # Unusable: too dirty
        _make_flake_record(
            flake_id="f4", image_id="img3", class_id=1, area_um2=120.0, cleanliness_score=0.45
        ),
        # Bilayer & trilayer
        _make_flake_record(
            flake_id="f5", image_id="img3", class_id=2, layer_label="2L_bilayer", area_um2=300.0
        ),
        _make_flake_record(
            flake_id="f6", image_id="img3", class_id=3, layer_label="3L_trilayer", area_um2=400.0
        ),
    ]

    rec_from_list = aggregate_chip_yield(flakes, "real_chip_A", params, config=cfg)
    df_from_step4 = flakes_to_dataframe(flakes)
    rec_from_df = aggregate_chip_yield(df_from_step4, "real_chip_A", params, config=cfg)

    assert rec_from_list.to_dict() == rec_from_df.to_dict()
    assert rec_from_list.is_simulated is False
    assert rec_from_list.data_source == "cleanroom_experiment"
    assert rec_from_list.n_frames_scanned == 3
    assert rec_from_list.total_flakes == 6
    assert rec_from_list.monolayer_count == 4
    assert rec_from_list.usable_monolayer_count == 2
    assert rec_from_list.bilayer_count == 1
    assert rec_from_list.total_1l_area_um2 == pytest.approx(555.0)
    assert rec_from_list.usable_1l_area_um2 == pytest.approx(400.0)
    assert rec_from_list.max_1l_area_um2 == pytest.approx(220.0)
    assert rec_from_list.mean_1l_cleanliness == pytest.approx(0.84)
    expected_score = compute_chip_yield_score(400.0, 2, 0.84, cfg)
    assert rec_from_list.yield_score == pytest.approx(expected_score)


def test_aggregate_chip_yield_empty_and_invalid_inputs() -> None:
    params = _default_recipe()
    empty_rec = aggregate_chip_yield([], "empty_chip", params)
    assert empty_rec.total_flakes == 0
    assert empty_rec.usable_monolayer_count == 0
    assert empty_rec.yield_score == 0.0
    assert empty_rec.n_frames_scanned == 1

    empty_df_rec = aggregate_chip_yield(
        flakes_to_dataframe([]), "empty_df_chip", params, n_frames_scanned=12
    )
    assert empty_df_rec.total_flakes == 0
    assert empty_df_rec.yield_score == 0.0
    assert empty_df_rec.n_frames_scanned == 12

    # Real Step 4 catalog compatibility check
    real_cat = REPO_ROOT / "outputs" / "catalogs" / "flake_catalog_contrast_gmm.csv"
    if real_cat.exists():
        cat_df = pd.read_csv(real_cat)
        first_img = str(cat_df["image_id"].iloc[0])
        chip_sub = cat_df.loc[cat_df["image_id"] == first_img]
        real_rec = aggregate_chip_yield(chip_sub, f"zenodo_{first_img[:8]}", params)
        assert real_rec.total_flakes == len(chip_sub)
        assert 0.0 <= real_rec.yield_score <= 1.0

    # Invalid inputs
    with pytest.raises(ValueError, match="missing required column"):
        aggregate_chip_yield(pd.DataFrame({"class_id": [1]}), "bad", params)
    with pytest.raises(ValueError, match="FlakeRecord"):
        aggregate_chip_yield(["not_a_record"], "bad", params)  # type: ignore[list-item]
    bad_df = pd.DataFrame(
        {"class_id": [True], "area_um2": [100.0], "cleanliness_score": [0.8]}
    )
    with pytest.raises(ValueError, match="class_id"):
        aggregate_chip_yield(bad_df, "bad_bool", params)


# ---------------------------------------------------------------------------
# 5. Simulated Cleanroom Logs & CSV Validation
# ---------------------------------------------------------------------------


def test_generate_simulated_logs_provenance_determinism_and_physics(
    default_sim_df: pd.DataFrame,
    default_config: OptimizationConfig,
    tmp_path: Path,
) -> None:
    df_repeat = generate_simulated_exfoliation_logs(default_config)
    pd.testing.assert_frame_equal(default_sim_df, df_repeat)

    # Explicit scientific honesty provenance flags
    assert len(default_sim_df) == 120
    assert bool(default_sim_df["is_simulated"].all()) is True
    assert set(default_sim_df["data_source"].unique()) == {"simulated_calibrated"}

    # Every row's yield_score matches compute_chip_yield_score
    for row in default_sim_df.itertuples(index=False):
        recomputed = compute_chip_yield_score(
            row.usable_1l_area_um2,
            row.usable_monolayer_count,
            row.mean_1l_cleanliness,
            default_config,
        )
        assert row.yield_score == pytest.approx(recomputed, abs=1e-5)

    # Realistic mechanical exfoliation physical trends
    by_clean = default_sim_df.groupby("substrate_cleaning")["yield_score"].mean()
    assert by_clean["o2_plasma"] > by_clean["uv_ozone"] > by_clean["solvent_only"]

    low_rh = default_sim_df.loc[default_sim_df["humidity_pct"] <= 30.0, "yield_score"].mean()
    high_rh = default_sim_df.loc[default_sim_df["humidity_pct"] >= 50.0, "yield_score"].mean()
    assert low_rh > high_rh

    slow_peel = default_sim_df.loc[
        default_sim_df["peel_speed_mm_s"] <= 8.0, "yield_score"
    ].mean()
    fast_peel = default_sim_df.loc[
        default_sim_df["peel_speed_mm_s"] >= 18.0, "yield_score"
    ].mean()
    assert slow_peel > fast_peel

    # Calibration CSV + save_path + reload round-trip
    cal_csv = tmp_path / "cal.csv"
    pd.DataFrame(
        {"class_id": [1, 1, 2], "area_um2": [140.0, 180.0, 300.0], "cleanliness_score": [0.85, 0.87, 0.80]}
    ).to_csv(cal_csv, index=False)
    save_csv = tmp_path / "nested" / "sim_logs.csv"
    small_cfg = OptimizationConfig(n_simulated_chips=20, seed=11)
    saved_df = generate_simulated_exfoliation_logs(
        small_cfg, calibration_csv=cal_csv, save_path=save_csv
    )
    reloaded = load_exfoliation_log_csv(save_csv, require_full_schema=True)
    assert len(reloaded) == len(saved_df) == 20
    assert bool(reloaded["is_simulated"].all()) is True


def test_validate_exfoliation_log_df_rejects_corrupt_data(
    default_sim_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    sample = default_sim_df.head(10).copy()

    # Minimal schema (user-uploaded real cleanroom CSV) is accepted
    minimal = sample[["chip_id", *EXFOLIATION_PARAM_NAMES, "yield_score"]].copy()
    assert len(validate_exfoliation_log_df(minimal)) == 10

    # Empty DataFrame
    with pytest.raises(ValueError, match="non-empty"):
        validate_exfoliation_log_df(sample.iloc[0:0])

    # Missing required column
    with pytest.raises(ValueError, match="missing required"):
        validate_exfoliation_log_df(sample.drop(columns=["peel_speed_mm_s"]))

    # Duplicate chip_id
    dup = sample.copy()
    dup.loc[dup.index[1], "chip_id"] = dup.loc[dup.index[0], "chip_id"]
    with pytest.raises(ValueError, match="Duplicate chip_id"):
        validate_exfoliation_log_df(dup)

    # Unknown category
    bad_cat = sample.copy()
    bad_cat.loc[bad_cat.index[0], "tape_type"] = "duct_tape"
    with pytest.raises(ValueError, match="tape_type"):
        validate_exfoliation_log_df(bad_cat)

    # Out-of-bounds parameter
    bad_bound = sample.copy()
    bad_bound.loc[bad_bound.index[0], "bake_temp_c"] = 250.0
    with pytest.raises(ValueError, match="bake_temp_c"):
        validate_exfoliation_log_df(bad_bound)

    # NaN and Inf
    bad_nan = sample.copy()
    bad_nan.loc[bad_nan.index[0], "yield_score"] = float("nan")
    with pytest.raises(ValueError, match="yield_score"):
        validate_exfoliation_log_df(bad_nan)

    bad_inf = sample.copy()
    bad_inf.loc[bad_inf.index[0], "humidity_pct"] = float("inf")
    with pytest.raises(ValueError, match="humidity_pct"):
        validate_exfoliation_log_df(bad_inf)

    # Boolean disguised as numeric
    bad_bool = sample.copy()
    bad_bool["contact_pressure_n"] = bad_bool["contact_pressure_n"].astype(object)
    bad_bool.loc[bad_bool.index[0], "contact_pressure_n"] = True
    with pytest.raises(ValueError, match="boolean"):
        validate_exfoliation_log_df(bad_bool)

    # Cross-column count inconsistency
    bad_counts = sample.copy()
    bad_counts.loc[bad_counts.index[0], "usable_monolayer_count"] = (
        int(bad_counts.loc[bad_counts.index[0], "monolayer_count"]) + 1
    )
    with pytest.raises(ValueError, match="usable_monolayer_count"):
        validate_exfoliation_log_df(bad_counts)

    # Purely numeric chip_id strings (e.g. '001', '202601') must remain valid on CSV load
    numeric_ids_df = sample.copy()
    numeric_ids_df["chip_id"] = [f"{i + 1:03d}" for i in range(len(numeric_ids_df))]
    numeric_csv = tmp_path / "numeric_chip_ids.csv"
    numeric_ids_df.to_csv(numeric_csv, index=False)
    reloaded_numeric = load_exfoliation_log_csv(numeric_csv, require_full_schema=True)
    assert reloaded_numeric["chip_id"].iloc[0] == "001"
    assert reloaded_numeric["chip_id"].tolist() == [f"{i + 1:03d}" for i in range(len(sample))]

    # Complex scalar disguised as numeric must raise ValueError cleanly
    bad_complex = sample.copy()
    bad_complex["bake_temp_c"] = bad_complex["bake_temp_c"].astype(object)
    bad_complex.loc[bad_complex.index[0], "bake_temp_c"] = np.complex128(100.0 + 1.0j)
    with pytest.raises(ValueError, match="non-numeric"):
        validate_exfoliation_log_df(bad_complex)

    # Missing file on load
    with pytest.raises(FileNotFoundError):
        load_exfoliation_log_csv(tmp_path / "does_not_exist.csv")


# ---------------------------------------------------------------------------
# 6. Cross-Validated Surrogate, Zero-Leakage Check, & Prediction Uncertainty
# ---------------------------------------------------------------------------


def test_fit_yield_surrogate_cv_accuracy_and_no_leakage(
    default_sim_df: pd.DataFrame,
    default_gbr_surrogate: YieldSurrogateBundle,
) -> None:
    # Honest cleanroom noise: solid predictive power, never fake ~0.999
    assert 0.70 <= default_gbr_surrogate.cv_r2 <= 0.88
    assert default_gbr_surrogate.cv_mae > 0.0
    assert default_gbr_surrogate.cv_rmse >= default_gbr_surrogate.cv_mae
    assert len(default_gbr_surrogate.fold_pipelines) == 5
    assert default_gbr_surrogate.oof_predictions.shape == (len(default_sim_df),)
    assert default_gbr_surrogate.is_simulated_data is True

    # Distinct preprocessor & model objects per fold (zero shared fitted state)
    prep_ids = {id(p.named_steps["prep"]) for p in default_gbr_surrogate.fold_pipelines}
    model_ids = {id(p.named_steps["model"]) for p in default_gbr_surrogate.fold_pipelines}
    assert len(prep_ids) == 5
    assert len(model_ids) == 5
    assert id(default_gbr_surrogate.full_pipeline.named_steps["prep"]) not in prep_ids

    # Permutation sanity check: shuffled target must yield low/negative OOF R^2
    rng = np.random.default_rng(1234)
    shuffled_df = default_sim_df.copy()
    shuffled_df["yield_score"] = rng.permutation(shuffled_df["yield_score"].to_numpy())
    fast_cfg = OptimizationConfig(n_estimators=40, max_depth=3, cv_folds=5, seed=42)
    null_surrogate = fit_yield_surrogate(shuffled_df, fast_cfg)
    assert null_surrogate.cv_r2 < 0.25

    # Prediction uncertainty & single-vs-batch parity
    recipe = _default_recipe()
    mean_single, std_single = predict_recipe_yield(default_gbr_surrogate, recipe)
    assert 0.0 <= mean_single <= 1.0
    assert math.isfinite(std_single) and std_single >= 0.0

    batch_df = pd.DataFrame([recipe, _default_recipe(substrate_cleaning="solvent_only")])
    means_b, stds_b = predict_recipe_batch(default_gbr_surrogate, batch_df)
    assert means_b.shape == (2,) and stds_b.shape == (2,)
    assert means_b[0] == pytest.approx(mean_single, abs=1e-12)
    assert stds_b[0] == pytest.approx(std_single, abs=1e-12)
    assert means_b[0] > means_b[1]  # o2_plasma > solvent_only

    # Too few rows for CV raises ValueError
    with pytest.raises(ValueError, match="fold"):
        fit_yield_surrogate(default_sim_df.head(3), OptimizationConfig(cv_folds=5))


# ---------------------------------------------------------------------------
# 7. Grouped TreeExplainer SHAP Additivity & Physics Ranking
# ---------------------------------------------------------------------------


def test_compute_shap_importance_additivity_and_drivers(
    default_sim_df: pd.DataFrame,
    default_gbr_surrogate: YieldSurrogateBundle,
) -> None:
    shap_summary = compute_shap_importance(default_gbr_surrogate, default_sim_df)
    assert isinstance(shap_summary, ShapSummary)
    assert shap_summary.raw_shap_values.shape == (
        len(default_sim_df),
        len(default_gbr_surrogate.transformed_feature_names),
    )
    assert shap_summary.grouped_shap_values.shape == (len(default_sim_df), 7)
    assert set(shap_summary.mean_abs_shap.keys()) == set(EXFOLIATION_PARAM_NAMES)

    # Exact additivity: expected_value + sum(grouped_shap) == full model prediction
    prep = default_gbr_surrogate.full_pipeline.named_steps["prep"]
    model = default_gbr_surrogate.full_pipeline.named_steps["model"]
    X_trans = prep.transform(default_sim_df[list(EXFOLIATION_PARAM_NAMES)])
    model_preds = model.predict(X_trans)
    reconstructed = shap_summary.expected_value + shap_summary.grouped_shap_values.sum(axis=1)
    assert np.allclose(reconstructed, model_preds, atol=1e-6)
    assert shap_summary.max_additivity_error < 1e-6

    # Ranking sorted descending & top physical drivers rank strongly
    vals = list(shap_summary.mean_abs_shap.values())
    assert vals == sorted(vals, reverse=True)
    assert tuple(shap_summary.mean_abs_shap.keys()) == shap_summary.ranked_features
    top_four = set(shap_summary.ranked_features[:4])
    assert {"substrate_cleaning", "bake_temp_c", "peel_speed_mm_s"}.issubset(top_four)

    # RandomForest surrogate also preserves exact SHAP additivity
    rf_cfg = OptimizationConfig(
        model_type="random_forest", n_estimators=40, max_depth=4, cv_folds=3, seed=42
    )
    rf_surrogate = fit_yield_surrogate(default_sim_df, rf_cfg)
    rf_shap = compute_shap_importance(rf_surrogate, default_sim_df)
    assert rf_shap.max_additivity_error < 1e-6


# ---------------------------------------------------------------------------
# 8. Optuna TPE Determinism, Diversity, Lift, & Strictly Finite JSON Export
# ---------------------------------------------------------------------------


def test_bayesian_optimization_determinism_diversity_and_json_export(
    default_sim_df: pd.DataFrame,
    default_gbr_surrogate: YieldSurrogateBundle,
    tmp_path: Path,
) -> None:
    opt_cfg = OptimizationConfig(
        n_trials=35, top_n_recipes=5, exploration_beta=0.0, optuna_seed=42
    )
    res_a = run_bayesian_recipe_optimization(default_gbr_surrogate, default_sim_df, opt_cfg)
    res_b = run_bayesian_recipe_optimization(default_gbr_surrogate, default_sim_df, opt_cfg)

    assert isinstance(res_a, OptimizationResult)
    assert res_a.best_recipe == res_b.best_recipe
    assert res_a.best_predicted_yield == pytest.approx(res_b.best_predicted_yield)
    assert res_a.top_recipes == res_b.top_recipes
    pd.testing.assert_frame_equal(res_a.trial_history, res_b.trial_history)

    assert len(res_a.trial_history) == 35
    assert np.all(np.diff(res_a.trial_history["running_best_objective"].to_numpy()) >= -1e-12)
    assert res_a.lift_vs_baseline_mean > 0.15
    assert res_a.best_predicted_yield > res_a.baseline_mean_yield

    # Top-N recipe diversity & validity
    assert len(res_a.top_recipes) == 5
    for rank_idx, entry in enumerate(res_a.top_recipes, start=1):
        assert entry["rank"] == rank_idx
        validate_exfoliation_params(
            {k: entry[k] for k in EXFOLIATION_PARAM_NAMES}
        )
    # Pairwise diversity across Top-5 recipes
    for i in range(len(res_a.top_recipes)):
        for j in range(i + 1, len(res_a.top_recipes)):
            a, b = res_a.top_recipes[i], res_a.top_recipes[j]
            diffs = []
            for name in EXFOLIATION_PARAM_NAMES:
                spec = EXFOLIATION_PARAM_SCHEMA[name]
                if spec["type"] == "categorical":
                    diffs.append(0.0 if a[name] == b[name] else 1.0)
                else:
                    diffs.append(abs(a[name] - b[name]) / (spec["high"] - spec["low"]))
            assert float(np.mean(diffs)) >= 0.08 - 1e-9

    # UCB exploration_beta > 0 check
    ucb_cfg = OptimizationConfig(
        n_trials=12, top_n_recipes=3, exploration_beta=0.5, optuna_seed=7
    )
    ucb_res = run_bayesian_recipe_optimization(default_gbr_surrogate, default_sim_df, ucb_cfg)
    expected_obj = (
        ucb_res.trial_history["predicted_yield_mean"]
        + 0.5 * ucb_res.trial_history["predicted_yield_std"]
    )
    assert np.allclose(ucb_res.trial_history["objective_value"], expected_obj, atol=1e-12)

    # Strictly finite JSON report export & round-trip
    shap_summary = compute_shap_importance(default_gbr_surrogate, default_sim_df)
    report_path = tmp_path / "reports" / "yield_optimization_report.json"
    written = export_optimization_report(
        default_gbr_surrogate, shap_summary, res_a, report_path
    )
    assert written.exists()

    def _reject_nonfinite(constant: str) -> Any:
        raise ValueError(f"Non-finite JSON constant encountered: {constant}")

    parsed = json.loads(
        written.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite
    )
    assert parsed["provenance"]["is_simulated"] is True
    assert parsed["surrogate_metrics"]["cv_r2"] == pytest.approx(
        default_gbr_surrogate.cv_r2
    )
    assert len(parsed["optimization"]["top_recipes"]) == 5
    assert parsed["shap_importance"]["max_additivity_error"] < 1e-6

    # Non-finite values must be rejected during JSON export
    corrupted_surrogate = replace(default_gbr_surrogate, cv_r2=float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        export_optimization_report(
            corrupted_surrogate, shap_summary, res_a, tmp_path / "bad.json"
        )
