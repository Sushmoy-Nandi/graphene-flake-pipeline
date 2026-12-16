"""Fast, deterministic unit tests for flake characterization and Raman ranking."""

from __future__ import annotations

from dataclasses import fields
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from graphene_pipeline.analyze import (
    DEFAULT_CLASS_NAMES,
    AnalysisConfig,
    FlakeRecord,
    classify_substrate_regime,
    compute_cleanliness_metrics,
    compute_flake_scores,
    export_catalog_csv,
    export_raman_shortlist,
    extract_flakes_from_prediction,
    flakes_to_dataframe,
    rank_raman_candidates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_COLUMNS = [f.name for f in fields(FlakeRecord)]
OPTIONAL_COLUMNS = {"predictive_entropy", "rank"}
NON_OPTIONAL_COLUMNS = [c for c in CANONICAL_COLUMNS if c not in OPTIONAL_COLUMNS]


# ---------------------------------------------------------------------------
# Deterministic Synthetic Builders
# ---------------------------------------------------------------------------


def _make_canvas(
    height: int = 128,
    width: int = 128,
    bg_rgb: tuple[float, float, float] = (100.0, 130.0, 150.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a uniform substrate RGB image, zero contrast map, and empty mask."""
    image_rgb = np.empty((height, width, 3), dtype=np.float32)
    image_rgb[:, :, 0] = bg_rgb[0]
    image_rgb[:, :, 1] = bg_rgb[1]
    image_rgb[:, :, 2] = bg_rgb[2]
    contrast_hwc = np.zeros((height, width, 3), dtype=np.float32)
    pred_mask = np.zeros((height, width), dtype=np.int32)
    return image_rgb, contrast_hwc, pred_mask


def _paint_flake(
    image_rgb: np.ndarray,
    contrast_hwc: np.ndarray,
    pred_mask: np.ndarray,
    mask: np.ndarray,
    *,
    class_id: int,
    contrast_rgb: tuple[float, float, float] = (0.08, 0.12, 0.05),
) -> None:
    """Stamp a synthetic flake region into RGB, contrast, and semantic mask arrays."""
    c_vec = np.asarray(contrast_rgb, dtype=np.float32)
    contrast_hwc[mask] = c_vec
    image_rgb[mask] = image_rgb[mask] * (1.0 - c_vec)
    pred_mask[mask] = class_id


def _make_flake_record(**overrides: Any) -> FlakeRecord:
    """Build a valid, deterministic FlakeRecord with targeted field overrides."""
    base: dict[str, Any] = {
        "flake_id": "img01_c1_001",
        "image_id": "img01",
        "model_name": "unet",
        "class_id": 1,
        "layer_label": "1L_monolayer",
        "area_px": 1000,
        "area_um2": 149.769,
        "major_axis_um": 14.0,
        "minor_axis_um": 12.0,
        "aspect_ratio": 1.1667,
        "solidity": 0.96,
        "extent": 0.85,
        "circularity": 0.84,
        "centroid_x_px": 64.0,
        "centroid_y_px": 64.0,
        "bbox_r0": 48,
        "bbox_c0": 48,
        "bbox_r1": 80,
        "bbox_c1": 80,
        "touches_border": False,
        "contrast_r": 0.08,
        "contrast_g": 0.12,
        "contrast_b": 0.05,
        "contrast_r_std": 0.004,
        "contrast_g_std": 0.005,
        "contrast_b_std": 0.003,
        "bg_r": 100.0,
        "bg_g": 130.0,
        "bg_b": 150.0,
        "substrate_regime": "blue_teal",
        "confidence": 0.92,
        "predictive_entropy": 0.05,
        "interior_contrast_std": 0.004,
        "residue_pixel_frac": 0.0,
        "cleanliness_score": 0.93,
        "shape_score": 0.974,
        "area_score": 0.62,
        "raman_priority_score": 0.86,
        "recommended_check": "Raman (2D/G ratio)",
        "verification_reason": "Clean 1L (150 um^2, conf 0.92, clean 0.93, sol 0.96)",
        "rank": None,
    }
    base.update(overrides)
    return FlakeRecord(**base)


# ---------------------------------------------------------------------------
# 1. AnalysisConfig Loading & Validation
# ---------------------------------------------------------------------------


def test_analysis_config_from_default_yaml_and_roundtrip() -> None:
    """AnalysisConfig.from_dict loads real configs/default.yaml accurately."""
    yaml_path = REPO_ROOT / "configs" / "default.yaml"
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh)

    cfg = AnalysisConfig.from_dict(raw_yaml)
    assert cfg.pixel_size_um == pytest.approx(0.387)
    assert cfg.num_classes == 5
    assert cfg.class_names == DEFAULT_CLASS_NAMES
    assert cfg.min_area_px == 200
    assert cfg.min_flake_area_um2 == pytest.approx(50.0)
    assert cfg.top_k_raman_candidates == 10
    assert cfg.target_layers == (1,)
    assert cfg.min_confidence == pytest.approx(0.65)
    assert cfg.exclude_border_flakes is True
    assert cfg.cleanliness_erosion_px == 2
    assert cfg.cleanliness_sigma_ref == pytest.approx(0.035)
    assert cfg.cleanliness_outlier_tol == pytest.approx(0.055)
    assert cfg.target_area_um2 == pytest.approx(400.0)
    assert cfg.weight_confidence == pytest.approx(0.30)
    assert cfg.weight_cleanliness == pytest.approx(0.30)
    assert cfg.weight_area == pytest.approx(0.25)
    assert cfg.weight_shape == pytest.approx(0.15)

    # JSON-safe dict round-trip preserves exact configuration values
    serialized = cfg.to_dict()
    json.dumps(serialized, allow_nan=False)
    reloaded = AnalysisConfig.from_dict(serialized)
    assert reloaded == cfg


def test_analysis_config_from_flat_dict_and_aliases() -> None:
    """AnalysisConfig.from_dict handles flat dicts, ranking_weights, and aliases."""
    flat = {
        "pixel_size_um": 0.25,
        "num_classes": 4,
        "classes": {0: "bg", 1: "mono", 2: "bi", 3: "tri"},
        "min_area_px": np.int64(120),
        "min_flake_area_um2": np.float32(25.0),
        "top_k_raman_candidates": 5,
        "target_layers": [2, 1, 2],  # duplicates deduplicated preserving order
        "min_confidence": 0.50,
        "exclude_border_flakes": np.bool_(False),
        "cleanliness_erosion_px": 1,
        "ranking_weights": {
            "confidence": 0.4,
            "cleanliness": 0.4,
            "area": 0.1,
            "shape": 0.1,
        },
        "unknown_extra_key": "ignored",
    }
    cfg = AnalysisConfig.from_dict(flat)
    assert cfg.pixel_size_um == pytest.approx(0.25)
    assert cfg.num_classes == 4
    assert cfg.class_names == {0: "bg", 1: "mono", 2: "bi", 3: "tri"}
    assert cfg.min_area_px == 120
    assert cfg.min_flake_area_um2 == pytest.approx(25.0)
    assert cfg.top_k_raman_candidates == 5
    assert cfg.target_layers == (2, 1)
    assert cfg.min_confidence == pytest.approx(0.50)
    assert cfg.exclude_border_flakes is False
    assert cfg.cleanliness_erosion_px == 1
    assert cfg.weight_confidence == pytest.approx(0.4)
    assert cfg.weight_shape == pytest.approx(0.1)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"pixel_size_um": 0.0},
        {"pixel_size_um": -0.387},
        {"pixel_size_um": float("nan")},
        {"pixel_size_um": float("inf")},
        {"pixel_size_um": True},
        {"pixel_size_um": np.bool_(True)},
        {"min_area_px": True},
        {"min_area_px": np.bool_(True)},
        {"min_area_px": 0},
        {"num_classes": True},
        {"num_classes": np.bool_(False)},
        {"num_classes": 1},
        {"min_confidence": -0.01},
        {"min_confidence": 1.01},
        {"min_confidence": True},
        {"min_confidence": np.bool_(True)},
        {"exclude_border_flakes": 1},
        {"target_layers": ()},
        {"target_layers": (0,)},
        {"target_layers": (5,)},
        {"target_layers": (-1,)},
        {"target_layers": (True,)},
        {"target_layers": (np.bool_(True),)},
        {"target_layers": "1"},
        {"class_names": {True: "bad_bool_key"}},
        {
            "weight_confidence": 0.0,
            "weight_cleanliness": 0.0,
            "weight_area": 0.0,
            "weight_shape": 0.0,
        },
        {"weight_area": -0.1},
        {"weight_confidence": np.bool_(True)},
    ],
)
def test_analysis_config_validation_errors(bad_kwargs: dict[str, Any]) -> None:
    """Invalid AnalysisConfig parameters strictly raise ValueError via init and from_dict."""
    with pytest.raises(ValueError):
        AnalysisConfig(**bad_kwargs)
    with pytest.raises(ValueError):
        AnalysisConfig.from_dict(bad_kwargs)


def test_analysis_config_from_dict_invalid_inputs() -> None:
    """from_dict rejects non-mappings, bad ranking_weights, and zero weight sums."""
    with pytest.raises(ValueError, match="mapping"):
        AnalysisConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="ranking_weights"):
        AnalysisConfig.from_dict({"ranking_weights": [0.25, 0.25, 0.25, 0.25]})

    with pytest.raises(ValueError, match="positive sum"):
        AnalysisConfig.from_dict(
            {
                "analysis": {
                    "ranking_weights": {
                        "confidence": 0.0,
                        "cleanliness": 0.0,
                        "area": 0.0,
                        "shape": 0.0,
                    }
                }
            }
        )


# ---------------------------------------------------------------------------
# 2. Substrate Regime Classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bg_rgb", "expected"),
    [
        ((100.0, 130.0, 150.0), "blue_teal"),
        ((100.0, 115.0, 140.0), "blue_teal"),  # exact threshold bg_G - bg_R == 15
        (np.array([90, 110, 145], dtype=np.uint8), "blue_teal"),
        ((135.0, 115.0, 165.0), "violet_purple"),
        ((100.0, 114.99, 140.0), "violet_purple"),  # just below threshold
        (np.array([140, 140, 170], dtype=np.float32), "violet_purple"),
    ],
)
def test_classify_substrate_regime(
    bg_rgb: tuple[float, float, float] | np.ndarray,
    expected: str,
) -> None:
    """Substrate regime splits exactly at bg_G - bg_R >= 15."""
    assert classify_substrate_regime(bg_rgb) == expected


@pytest.mark.parametrize(
    "bad_bg",
    [
        "rgb",
        (100.0, 120.0),
        (100.0, 120.0, 140.0, 255.0),
        np.array([True, False, True]),
        (100.0, float("nan"), 140.0),
        (100.0, float("inf"), 140.0),
    ],
)
def test_classify_substrate_regime_invalid_raises(bad_bg: Any) -> None:
    """Invalid substrate RGB vectors raise ValueError."""
    with pytest.raises(ValueError):
        classify_substrate_regime(bad_bg)


# ---------------------------------------------------------------------------
# 3. Synthetic Geometry Accuracy
# ---------------------------------------------------------------------------


def test_geometry_accuracy_on_synthetic_shapes() -> None:
    """Verify exact area, physical calibration, solidity, aspect ratio, circularity, border."""
    px_um = 0.5
    cfg = AnalysisConfig(pixel_size_um=px_um, min_area_px=50)
    image_rgb, contrast_hwc, pred_mask = _make_canvas(
        height=160, width=160, bg_rgb=(100.0, 130.0, 150.0)
    )

    # 1) Centered 20x20 convex square (class 1)
    sq_mask = np.zeros((160, 160), dtype=bool)
    sq_mask[20:40, 20:40] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, sq_mask, class_id=1)

    # 2) Elongated 10x40 strip (class 2)
    strip_mask = np.zeros((160, 160), dtype=bool)
    strip_mask[60:70, 20:60] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, strip_mask, class_id=2)

    # 3) Concave C-shaped flake: 24x24 box minus 12x16 right-side notch (class 3)
    c_mask = np.zeros((160, 160), dtype=bool)
    c_mask[95:119, 20:44] = True
    c_mask[101:113, 28:44] = False
    _paint_flake(image_rgb, contrast_hwc, pred_mask, c_mask, class_id=3)

    # 4) Border-touching 16x16 square at top-right corner (class 4)
    border_mask = np.zeros((160, 160), dtype=bool)
    border_mask[0:16, 144:160] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, border_mask, class_id=4)

    records = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="geom_frame",
        model_name="synthetic",
        config=cfg,
    )
    by_class = {r.class_id: r for r in records}
    assert set(by_class) == {1, 2, 3, 4}

    sq = by_class[1]
    assert sq.area_px == 400
    assert sq.area_um2 == pytest.approx(400 * px_um**2)
    assert (sq.bbox_r0, sq.bbox_c0, sq.bbox_r1, sq.bbox_c1) == (20, 20, 40, 40)
    assert sq.centroid_x_px == pytest.approx(29.5)
    assert sq.centroid_y_px == pytest.approx(29.5)
    assert sq.solidity == pytest.approx(1.0, abs=1e-6)
    assert sq.extent == pytest.approx(1.0, abs=1e-6)
    assert sq.aspect_ratio == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < sq.circularity <= 1.0
    assert sq.touches_border is False

    strip = by_class[2]
    assert strip.area_px == 400
    assert strip.area_um2 == pytest.approx(400 * px_um**2)
    assert strip.aspect_ratio > 2.5
    assert strip.major_axis_um > 2.5 * strip.minor_axis_um
    assert strip.solidity == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < strip.circularity < sq.circularity <= 1.0
    assert strip.touches_border is False

    concave = by_class[3]
    expected_c_area = 24 * 24 - 12 * 16
    assert concave.area_px == expected_c_area
    assert concave.area_um2 == pytest.approx(expected_c_area * px_um**2)
    assert concave.solidity < 0.75
    assert concave.solidity < sq.solidity
    assert 0.0 < concave.circularity <= 1.0
    assert concave.touches_border is False

    border = by_class[4]
    assert border.area_px == 256
    assert border.area_um2 == pytest.approx(256 * px_um**2)
    assert border.touches_border is True
    assert 0.0 < border.circularity <= 1.0


def test_touches_border_all_four_edges() -> None:
    """Flakes touching any of the 4 image edges report touches_border=True."""
    cfg = AnalysisConfig(min_area_px=40)
    h, w = 80, 80
    edge_boxes = [
        (0, 30, 10, 40),        # top edge
        (h - 10, 30, h, 40),    # bottom edge
        (30, 0, 40, 10),        # left edge
        (30, w - 10, 40, w),    # right edge
    ]
    for idx, (r0, c0, r1, c1) in enumerate(edge_boxes):
        image_rgb, contrast_hwc, pred_mask = _make_canvas(h, w)
        mask = np.zeros((h, w), dtype=bool)
        mask[r0:r1, c0:c1] = True
        _paint_flake(image_rgb, contrast_hwc, pred_mask, mask, class_id=1)
        recs = extract_flakes_from_prediction(
            image_rgb,
            contrast_hwc,
            pred_mask,
            image_id=f"edge_{idx}",
            model_name="synthetic",
            config=cfg,
        )
        assert len(recs) == 1
        assert recs[0].touches_border is True


# ---------------------------------------------------------------------------
# 4. Cleanliness Physics Invariants & Fallbacks
# ---------------------------------------------------------------------------


def test_cleanliness_uniform_vs_residue_and_folds() -> None:
    """Uniform flake scores ~1.0; bright adhesive specks and dark folds degrade metrics."""
    base_contrast = np.array([0.08, 0.12, 0.05], dtype=np.float32)
    mask = np.ones((24, 24), dtype=bool)
    uniform_crop = np.broadcast_to(base_contrast, (24, 24, 3)).copy()

    clean_score, clean_std, clean_res = compute_cleanliness_metrics(
        uniform_crop, mask, erosion_px=2
    )
    assert clean_score == pytest.approx(1.0, abs=1e-6)
    assert clean_std == pytest.approx(0.0, abs=1e-6)
    assert clean_res == 0.0

    # Add bright adhesive residue specks (negative optical contrast spikes) in interior
    speck_crop = uniform_crop.copy()
    speck_crop[6:10, 6:10, :] = np.array([-0.25, -0.20, -0.18], dtype=np.float32)
    speck_score, speck_std, speck_res = compute_cleanliness_metrics(
        speck_crop, mask, erosion_px=2
    )
    # Eroded interior of 24x24 mask with erosion_px=2 is 20x20 = 400 px; 16 px are specks
    assert speck_res == pytest.approx(16.0 / 400.0, abs=1e-6)
    assert speck_std > clean_std
    assert 0.0 <= speck_score < clean_score

    # Add dark multilayer fold (high positive contrast band) in interior
    fold_crop = uniform_crop.copy()
    fold_crop[8:14, 5:15, :] = np.array([0.35, 0.42, 0.30], dtype=np.float32)
    fold_score, fold_std, fold_res = compute_cleanliness_metrics(
        fold_crop, mask, erosion_px=2
    )
    assert fold_res == pytest.approx(60.0 / 400.0, abs=1e-6)
    assert fold_std > clean_std
    assert 0.0 <= fold_score < speck_score < clean_score


def test_cleanliness_ignores_2px_boundary_ring_noise() -> None:
    """Boundary-only optical blur/noise within 2 px edge ring is ignored by erosion_px=2."""
    base_contrast = np.array([0.08, 0.12, 0.05], dtype=np.float32)
    mask = np.ones((24, 24), dtype=bool)
    edge_noisy = np.broadcast_to(base_contrast, (24, 24, 3)).copy()

    # Corrupt the 2-pixel boundary ring severely while keeping interior uniform
    edge_ring = np.zeros((24, 24), dtype=bool)
    edge_ring[:2, :] = True
    edge_ring[-2:, :] = True
    edge_ring[:, :2] = True
    edge_ring[:, -2:] = True
    edge_noisy[edge_ring] = np.array([0.75, -0.40, 0.60], dtype=np.float32)

    score_eroded, std_eroded, res_eroded = compute_cleanliness_metrics(
        edge_noisy, mask, erosion_px=2
    )
    assert score_eroded == pytest.approx(1.0, abs=1e-6)
    assert std_eroded == pytest.approx(0.0, abs=1e-6)
    assert res_eroded == 0.0

    # Without erosion, the same edge noise penalizes cleanliness substantially
    score_raw, std_raw, res_raw = compute_cleanliness_metrics(
        edge_noisy, mask, erosion_px=0
    )
    assert score_raw < 0.70
    assert std_raw > 0.10
    assert res_raw > 0.25


def test_cleanliness_thin_flake_erosion_fallbacks() -> None:
    """Narrow 3-px flakes gracefully fall back to 1-px erosion and then un-eroded mask."""
    base_contrast = np.array([0.09, 0.13, 0.06], dtype=np.float32)

    # Case A: 3x30 ribbon -> 2-px erosion empties mask, 1-px erosion leaves 1x28=28 >= 16 px
    ribbon_mask = np.ones((3, 30), dtype=bool)
    ribbon_crop = np.broadcast_to(base_contrast, (3, 30, 3)).copy()
    # Add noise only on outer 1-px border; 1-px erosion fallback should ignore it
    ribbon_crop[0, :, :] = 0.50
    ribbon_crop[2, :, :] = -0.30
    ribbon_crop[:, 0, :] = 0.50
    ribbon_crop[:, 29, :] = -0.30

    score_a, std_a, res_a = compute_cleanliness_metrics(
        ribbon_crop, ribbon_mask, erosion_px=2
    )
    assert math.isfinite(score_a) and math.isfinite(std_a) and math.isfinite(res_a)
    assert score_a == pytest.approx(1.0, abs=1e-6)
    assert std_a == pytest.approx(0.0, abs=1e-6)
    assert res_a == 0.0

    # Case B: 3x10 short ribbon -> both 2-px (0 px) and 1-px (8 px < 16) fall back to full mask
    short_mask = np.ones((3, 10), dtype=bool)
    short_crop = np.broadcast_to(base_contrast, (3, 10, 3)).copy()
    short_crop[1, 5, :] = np.array([0.30, 0.35, 0.25], dtype=np.float32)

    score_b, std_b, res_b = compute_cleanliness_metrics(
        short_crop, short_mask, erosion_px=2
    )
    assert math.isfinite(score_b) and math.isfinite(std_b) and math.isfinite(res_b)
    assert 0.0 <= score_b < 1.0
    assert std_b > 0.0
    assert res_b == pytest.approx(1.0 / 30.0, abs=1e-6)


def test_cleanliness_invalid_inputs_raise_value_error() -> None:
    """Empty mask, mismatched shape, non-finite contrast, or bad params raise ValueError."""
    contrast = np.zeros((16, 16, 3), dtype=np.float32)

    # Empty mask
    with pytest.raises(ValueError, match="at least one True"):
        compute_cleanliness_metrics(contrast, np.zeros((16, 16), dtype=bool))

    # Mismatched spatial shape
    with pytest.raises(ValueError, match="does not match"):
        compute_cleanliness_metrics(contrast, np.ones((12, 16), dtype=bool))

    # Wrong mask ndim
    with pytest.raises(ValueError, match="2D array"):
        compute_cleanliness_metrics(contrast, np.ones((16, 16, 1), dtype=bool))

    # Float mask dtype
    with pytest.raises(ValueError, match="boolean or integer"):
        compute_cleanliness_metrics(contrast, np.ones((16, 16), dtype=np.float32))

    # Non-finite contrast
    bad_contrast = contrast.copy()
    bad_contrast[4, 4, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_cleanliness_metrics(bad_contrast, np.ones((16, 16), dtype=bool))

    # Invalid hyperparameters
    valid_mask = np.ones((16, 16), dtype=bool)
    with pytest.raises(ValueError, match="erosion_px"):
        compute_cleanliness_metrics(contrast, valid_mask, erosion_px=-1)
    with pytest.raises(ValueError, match="sigma_ref"):
        compute_cleanliness_metrics(contrast, valid_mask, sigma_ref=0.0)
    with pytest.raises(ValueError, match="outlier_tol"):
        compute_cleanliness_metrics(contrast, valid_mask, outlier_tol=-0.05)


# ---------------------------------------------------------------------------
# 5. Flake Extraction: U-Net prob_map & Contrast-GMM pred_instances
# ---------------------------------------------------------------------------


def test_extract_flakes_unet_prob_map_entropy_and_speckle_filtering() -> None:
    """U-Net prob_map mode extracts >= min_area_px components with accurate confidence & entropy."""
    cfg = AnalysisConfig(pixel_size_um=0.387, min_area_px=100, num_classes=5)
    h, w = 128, 128
    image_rgb, contrast_hwc, pred_mask = _make_canvas(h, w, bg_rgb=(135.0, 115.0, 165.0))

    # Sharp-confidence 1L flake (20x20 = 400 px)
    flake_sharp = np.zeros((h, w), dtype=bool)
    flake_sharp[15:35, 15:35] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, flake_sharp, class_id=1)

    # Uncertain uniform-probability 1L flake (15x15 = 225 px)
    flake_uncertain = np.zeros((h, w), dtype=bool)
    flake_uncertain[15:30, 65:80] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, flake_uncertain, class_id=1)

    # Medium-confidence 2L flake (12x12 = 144 px)
    flake_2l = np.zeros((h, w), dtype=bool)
    flake_2l[75:87, 30:42] = True
    _paint_flake(
        image_rgb,
        contrast_hwc,
        pred_mask,
        flake_2l,
        class_id=2,
        contrast_rgb=(0.16, 0.22, 0.11),
    )

    # Sub-threshold speckles (< 100 px) in classes 1 and 3 must be ignored
    speckle_1l = np.zeros((h, w), dtype=bool)
    speckle_1l[100:106, 100:106] = True  # 36 px < 100
    _paint_flake(image_rgb, contrast_hwc, pred_mask, speckle_1l, class_id=1)

    speckle_3l = np.zeros((h, w), dtype=bool)
    speckle_3l[100:108, 10:18] = True  # 64 px < 100
    _paint_flake(image_rgb, contrast_hwc, pred_mask, speckle_3l, class_id=3)

    # Construct prob_map: default background high confidence
    prob_map = np.zeros((5, h, w), dtype=np.float32)
    prob_map[0] = 0.99
    prob_map[1:] = 0.0025

    # Sharp flake: exact one-hot on class 1 -> entropy == 0.0 (no log(0) warning/NaN)
    prob_map[:, flake_sharp] = np.array([[0.0], [1.0], [0.0], [0.0], [0.0]])
    # Uncertain flake: exact uniform across 5 classes -> entropy == 1.0
    prob_map[:, flake_uncertain] = 0.20
    # 2L flake: confident class 2
    prob_map[:, flake_2l] = np.array([[0.02], [0.05], [0.85], [0.05], [0.03]])

    records = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="unet_tile",
        model_name="unet",
        config=cfg,
        prob_map=prob_map,
    )

    # Exactly 3 valid flakes ordered by (class_id, -area_px, bbox_r0, bbox_c0)
    assert len(records) == 3
    assert [r.flake_id for r in records] == [
        "unet_tile_c1_001",
        "unet_tile_c1_002",
        "unet_tile_c2_001",
    ]
    assert [r.area_px for r in records] == [400, 225, 144]

    rec_sharp, rec_uncertain, rec_2l = records
    assert rec_sharp.substrate_regime == "violet_purple"
    assert rec_sharp.confidence == pytest.approx(1.0, abs=1e-6)
    assert rec_sharp.predictive_entropy == pytest.approx(0.0, abs=1e-6)

    assert rec_uncertain.confidence == pytest.approx(0.20, abs=1e-5)
    assert rec_uncertain.predictive_entropy == pytest.approx(1.0, abs=1e-5)

    assert rec_2l.layer_label == "2L_bilayer"
    assert rec_2l.confidence == pytest.approx(0.85, abs=1e-5)
    assert rec_2l.predictive_entropy is not None
    assert 0.10 < rec_2l.predictive_entropy < 0.60
    assert all(r.rank is None for r in records)


def test_extract_flakes_contrast_gmm_pred_instances_modes() -> None:
    """Contrast-GMM pred_instances supports mask_crop, binary_mask, and full mask."""
    cfg = AnalysisConfig(pixel_size_um=0.4, min_area_px=100, num_classes=5)
    h, w = 128, 128
    image_rgb, contrast_hwc, pred_mask = _make_canvas(h, w, bg_rgb=(95.0, 130.0, 155.0))

    # Instance A: bbox + mask_crop (with 2-px padding inside bbox to test tight cropping)
    crop_a = np.zeros((24, 24), dtype=bool)
    crop_a[2:22, 2:22] = True  # 20x20 = 400 px
    full_a = np.zeros((h, w), dtype=bool)
    full_a[10:34, 10:34] = crop_a
    _paint_flake(image_rgb, contrast_hwc, pred_mask, full_a, class_id=1)

    # Instance B: bbox + binary_mask (15x15 = 225 px, class 2)
    bin_b = np.ones((15, 15), dtype=np.uint8)
    full_b = np.zeros((h, w), dtype=bool)
    full_b[50:65, 20:35] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, full_b, class_id=2)

    # Instance C: full-frame mask (12x12 = 144 px, class 3)
    full_c = np.zeros((h, w), dtype=bool)
    full_c[80:92, 70:82] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, full_c, class_id=3)

    # Ignored instances: background class 0, tiny speckle < min_area_px, empty mask
    bg_inst = {
        "class_id": 0,
        "bbox": (0, 0, 20, 20),
        "mask_crop": np.ones((20, 20), dtype=bool),
        "confidence": 0.99,
    }
    small_inst = {
        "class_id": 1,
        "bbox": (100, 100, 108, 108),
        "mask_crop": np.ones((8, 8), dtype=bool),  # 64 px < 100
        "confidence": 0.95,
    }
    empty_inst = {
        "class_id": 1,
        "bbox": (40, 80, 60, 100),
        "mask_crop": np.zeros((20, 20), dtype=bool),
        "confidence": 0.90,
    }

    pred_instances = [
        {"class_id": 3, "mask": full_c, "confidence": 0.77},
        bg_inst,
        small_inst,
        empty_inst,
        {"class_id": 2, "bbox": (50, 20, 65, 35), "binary_mask": bin_b, "confidence": 0.84},
        {"class_id": 1, "bbox": (10, 10, 34, 34), "mask_crop": crop_a, "confidence": 0.91},
    ]

    records = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="gmm_frame",
        model_name="contrast_gmm",
        config=cfg,
        prob_map=None,
        pred_instances=pred_instances,
    )

    assert len(records) == 3
    assert [r.class_id for r in records] == [1, 2, 3]
    assert [r.area_px for r in records] == [400, 225, 144]
    assert [r.confidence for r in records] == pytest.approx([0.91, 0.84, 0.77])
    assert all(r.predictive_entropy is None for r in records)
    assert all(r.substrate_regime == "blue_teal" for r in records)

    # Tightened bounding box for padded mask_crop
    assert (records[0].bbox_r0, records[0].bbox_c0, records[0].bbox_r1, records[0].bbox_c1) == (
        12,
        12,
        32,
        32,
    )

    # Deterministic ordering across repeated runs & reversed instance order
    records_reversed = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="gmm_frame",
        model_name="contrast_gmm",
        config=cfg,
        prob_map=None,
        pred_instances=list(reversed(pred_instances)),
    )
    assert records == records_reversed


def test_extract_flakes_empty_mask_and_determinism() -> None:
    """All-background mask returns []; repeated prob_map extraction is bit-identical."""
    cfg = AnalysisConfig(min_area_px=50)
    image_rgb, contrast_hwc, pred_mask = _make_canvas(64, 64)
    assert (
        extract_flakes_from_prediction(
            image_rgb,
            contrast_hwc,
            pred_mask,
            image_id="blank",
            model_name="unet",
            config=cfg,
        )
        == []
    )

    # Two identical-area 1L squares at different positions -> deterministic bbox tie-break
    m1 = np.zeros((64, 64), dtype=bool)
    m1[10:20, 40:50] = True
    m2 = np.zeros((64, 64), dtype=bool)
    m2[10:20, 10:20] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m1, class_id=1)
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m2, class_id=1)

    run1 = extract_flakes_from_prediction(
        image_rgb, contrast_hwc, pred_mask, image_id="det", model_name="unet", config=cfg
    )
    run2 = extract_flakes_from_prediction(
        image_rgb, contrast_hwc, pred_mask, image_id="det", model_name="unet", config=cfg
    )
    assert run1 == run2
    assert [r.bbox_c0 for r in run1] == [10, 40]


def test_extract_flakes_invalid_inputs_raise_value_error() -> None:
    """extract_flakes_from_prediction rejects invalid shapes, labels, IDs, and instances."""
    image_rgb, contrast_hwc, pred_mask = _make_canvas(32, 32)
    cfg = AnalysisConfig(min_area_px=10, num_classes=5)

    with pytest.raises(ValueError, match="image_id"):
        extract_flakes_from_prediction(
            image_rgb, contrast_hwc, pred_mask, image_id=" ", model_name="unet", config=cfg
        )
    with pytest.raises(ValueError, match="does not match"):
        extract_flakes_from_prediction(
            image_rgb,
            np.zeros((16, 32, 3), dtype=np.float32),
            pred_mask,
            image_id="img",
            model_name="unet",
            config=cfg,
        )
    bad_mask = pred_mask.copy()
    bad_mask[0, 0] = 5  # out of range for num_classes=5
    with pytest.raises(ValueError, match="labels must lie"):
        extract_flakes_from_prediction(
            image_rgb, contrast_hwc, bad_mask, image_id="img", model_name="unet", config=cfg
        )
    with pytest.raises(ValueError, match="prob_map shape mismatch"):
        extract_flakes_from_prediction(
            image_rgb,
            contrast_hwc,
            pred_mask,
            image_id="img",
            model_name="unet",
            config=cfg,
            prob_map=np.zeros((3, 32, 32), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="class_id"):
        extract_flakes_from_prediction(
            image_rgb,
            contrast_hwc,
            pred_mask,
            image_id="img",
            model_name="contrast_gmm",
            config=cfg,
            pred_instances=[{"mask": np.ones((32, 32), dtype=bool)}],
        )
    with pytest.raises(ValueError, match="must provide either"):
        extract_flakes_from_prediction(
            image_rgb,
            contrast_hwc,
            pred_mask,
            image_id="img",
            model_name="contrast_gmm",
            config=cfg,
            pred_instances=[{"class_id": 1}],
        )


# ---------------------------------------------------------------------------
# 6. Ranking, Filtering, Scoring, Non-Mutation & Recommended Checks
# ---------------------------------------------------------------------------


def test_rank_raman_candidates_filtering_and_non_mutation() -> None:
    """rank_raman_candidates filters accurately, truncates to top_k, and never mutates inputs."""
    cfg = AnalysisConfig(
        target_layers=(1,),
        min_flake_area_um2=50.0,
        min_confidence=0.65,
        exclude_border_flakes=True,
        top_k_raman_candidates=2,
    )

    eligible_best = _make_flake_record(
        flake_id="f_best", class_id=1, area_um2=300.0, confidence=0.95, raman_priority_score=0.92
    )
    eligible_mid = _make_flake_record(
        flake_id="f_mid", class_id=1, area_um2=180.0, confidence=0.80, raman_priority_score=0.78
    )
    eligible_third = _make_flake_record(
        flake_id="f_third", class_id=1, area_um2=100.0, confidence=0.72, raman_priority_score=0.65
    )
    wrong_layer = _make_flake_record(
        flake_id="f_2l", class_id=2, layer_label="2L_bilayer", raman_priority_score=0.99
    )
    too_small = _make_flake_record(
        flake_id="f_small", class_id=1, area_um2=49.9, raman_priority_score=0.98
    )
    low_conf = _make_flake_record(
        flake_id="f_lowconf", class_id=1, confidence=0.64, raman_priority_score=0.97
    )
    border_flake = _make_flake_record(
        flake_id="f_border", class_id=1, touches_border=True, raman_priority_score=0.96
    )

    inputs = [
        eligible_third,
        wrong_layer,
        too_small,
        low_conf,
        border_flake,
        eligible_best,
        eligible_mid,
    ]
    shortlist = rank_raman_candidates(inputs, config=cfg)

    assert [r.flake_id for r in shortlist] == ["f_best", "f_mid"]
    assert [r.rank for r in shortlist] == [1, 2]

    # Non-mutating: caller's input objects keep rank=None and distinct identity
    assert all(f.rank is None for f in inputs)
    assert shortlist[0] is not eligible_best
    assert shortlist[1] is not eligible_mid

    # Keyword overrides widen filtering dynamically
    widened = rank_raman_candidates(
        inputs,
        config=cfg,
        top_k=10,
        target_layers=(1, 2),
        min_area_um2=40.0,
        min_confidence=0.60,
        exclude_border=False,
    )
    assert len(widened) == len(inputs)
    assert [r.rank for r in widened] == list(range(1, len(inputs) + 1))
    assert widened[0].flake_id == "f_2l"


def test_rank_raman_candidates_empty_and_zero_passing() -> None:
    """Empty input and zero-passing candidate pools return empty lists cleanly."""
    assert rank_raman_candidates([]) == []

    failing = [
        _make_flake_record(flake_id="low", class_id=1, confidence=0.20),
        _make_flake_record(flake_id="border", class_id=1, touches_border=True),
        _make_flake_record(flake_id="wrong_cls", class_id=3, layer_label="3L_trilayer"),
    ]
    assert rank_raman_candidates(failing) == []


def test_rank_raman_candidates_deterministic_tie_breaking() -> None:
    """Ties break deterministically by (-cleanliness_score, -area_um2, flake_id)."""
    f_a = _make_flake_record(
        flake_id="img_b", raman_priority_score=0.85, cleanliness_score=0.90, area_um2=100.0
    )
    f_b = _make_flake_record(
        flake_id="img_a", raman_priority_score=0.85, cleanliness_score=0.90, area_um2=100.0
    )
    f_c = _make_flake_record(
        flake_id="img_c", raman_priority_score=0.85, cleanliness_score=0.90, area_um2=150.0
    )
    f_d = _make_flake_record(
        flake_id="img_d", raman_priority_score=0.85, cleanliness_score=0.95, area_um2=80.0
    )
    ranked = rank_raman_candidates([f_a, f_b, f_c, f_d])
    assert [r.flake_id for r in ranked] == ["img_d", "img_c", "img_a", "img_b"]
    assert [r.rank for r in ranked] == [1, 2, 3, 4]


def test_ranking_prefers_clean_compact_large_high_conf_monolayer() -> None:
    """End-to-end extraction + ranking strictly prefers high-quality 1L over dirty/elongated/tiny."""
    cfg = AnalysisConfig(
        pixel_size_um=0.5,
        min_area_px=100,
        min_flake_area_um2=25.0,
        min_confidence=0.60,
        target_layers=(1,),
        top_k_raman_candidates=5,
    )
    h, w = 180, 180
    image_rgb, contrast_hwc, pred_mask = _make_canvas(h, w)

    # Ideal 1L: large 36x36 = 1296 px (324 um^2), uniform, compact, high confidence 0.96
    ideal_mask = np.zeros((h, w), dtype=bool)
    ideal_mask[15:51, 15:51] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, ideal_mask, class_id=1)

    # Dirty elongated small 1L: 8x20 = 160 px (40 um^2), residue-contaminated, lower confidence 0.68
    poor_mask = np.zeros((h, w), dtype=bool)
    poor_mask[100:108, 20:40] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, poor_mask, class_id=1)
    # Contaminate poor flake interior with residue spikes
    contrast_hwc[101:107, 22:38:2, :] = np.array([-0.30, 0.45, -0.25], dtype=np.float32)

    instances = [
        {"class_id": 1, "mask": poor_mask, "confidence": 0.68},
        {"class_id": 1, "mask": ideal_mask, "confidence": 0.96},
    ]
    extracted = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="rank_e2e",
        model_name="contrast_gmm",
        config=cfg,
        pred_instances=instances,
    )
    ranked = rank_raman_candidates(extracted, config=cfg)
    assert len(ranked) == 2

    top, bottom = ranked
    assert top.area_px == 1296
    assert bottom.area_px == 160
    assert top.raman_priority_score > bottom.raman_priority_score
    assert top.cleanliness_score > bottom.cleanliness_score
    assert top.shape_score > bottom.shape_score
    assert top.area_score > bottom.area_score
    assert top.rank == 1
    assert bottom.rank == 2

    # Sanity check compute_flake_scores weight scale invariance
    cfg_scaled = AnalysisConfig(
        pixel_size_um=cfg.pixel_size_um,
        min_flake_area_um2=cfg.min_flake_area_um2,
        target_area_um2=cfg.target_area_um2,
        weight_confidence=3.0,
        weight_cleanliness=3.0,
        weight_area=2.5,
        weight_shape=1.5,
    )
    s1 = compute_flake_scores(
        area_um2=200.0,
        solidity=0.95,
        aspect_ratio=1.2,
        confidence=0.9,
        cleanliness_score=0.9,
        config=cfg,
    )
    s2 = compute_flake_scores(
        area_um2=200.0,
        solidity=0.95,
        aspect_ratio=1.2,
        confidence=0.9,
        cleanliness_score=0.9,
        config=cfg_scaled,
    )
    assert s1 == pytest.approx(s2, abs=1e-12)


def test_recommended_check_rules_across_layers_and_cleanliness() -> None:
    """Clean 1L/2L get 'Raman (2D/G ratio)'; 3L/4L or dirty 1L (<0.70) get 'Raman + AFM'."""
    cfg = AnalysisConfig(pixel_size_um=0.4, min_area_px=100, num_classes=5)
    h, w = 200, 200
    image_rgb, contrast_hwc, pred_mask = _make_canvas(h, w)

    # Clean 1L
    m_1l_clean = np.zeros((h, w), dtype=bool)
    m_1l_clean[10:30, 10:30] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m_1l_clean, class_id=1)

    # Dirty 1L (heavily contaminated so cleanliness_score < 0.70)
    m_1l_dirty = np.zeros((h, w), dtype=bool)
    m_1l_dirty[10:30, 60:80] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m_1l_dirty, class_id=1)
    # Contaminate 35% of interior pixels strongly
    contrast_hwc[12:28, 62:68, :] = np.array([0.55, -0.35, 0.50], dtype=np.float32)

    # Clean 2L
    m_2l_clean = np.zeros((h, w), dtype=bool)
    m_2l_clean[60:80, 10:30] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m_2l_clean, class_id=2)

    # Clean 3L
    m_3l_clean = np.zeros((h, w), dtype=bool)
    m_3l_clean[110:130, 10:30] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m_3l_clean, class_id=3)

    # Clean 4L
    m_4l_clean = np.zeros((h, w), dtype=bool)
    m_4l_clean[150:170, 10:30] = True
    _paint_flake(image_rgb, contrast_hwc, pred_mask, m_4l_clean, class_id=4)

    records = extract_flakes_from_prediction(
        image_rgb,
        contrast_hwc,
        pred_mask,
        image_id="rec_check",
        model_name="unet",
        config=cfg,
    )
    assert len(records) == 5

    # Two 1L flakes: bbox_c0 == 10 is clean, bbox_c0 == 60 is dirty
    one_l = sorted([r for r in records if r.class_id == 1], key=lambda r: r.bbox_c0)
    rec_1l_clean, rec_1l_dirty = one_l
    rec_2l_clean = next(r for r in records if r.class_id == 2)
    rec_3l_clean = next(r for r in records if r.class_id == 3)
    rec_4l_clean = next(r for r in records if r.class_id == 4)

    assert rec_1l_clean.cleanliness_score >= 0.70
    assert rec_1l_clean.recommended_check == "Raman (2D/G ratio)"
    assert rec_1l_clean.verification_reason.startswith("Clean 1L")

    assert rec_1l_dirty.cleanliness_score < 0.70
    assert rec_1l_dirty.recommended_check == "Raman + AFM"
    assert rec_1l_dirty.verification_reason.startswith("Residue-flagged 1L")

    assert rec_2l_clean.cleanliness_score >= 0.70
    assert rec_2l_clean.recommended_check == "Raman (2D/G ratio)"

    assert rec_3l_clean.cleanliness_score >= 0.70
    assert rec_3l_clean.recommended_check == "Raman + AFM"

    assert rec_4l_clean.cleanliness_score >= 0.70
    assert rec_4l_clean.recommended_check == "Raman + AFM"


# ---------------------------------------------------------------------------
# 7. Export Helpers: DataFrame, CSV, and Strictly Finite JSON Round-Trips
# ---------------------------------------------------------------------------


def test_exports_empty_input_preserve_canonical_schema(tmp_path: Path) -> None:
    """Empty flake lists preserve exact FlakeRecord schema across DataFrame, CSV, and JSON."""
    empty_df = flakes_to_dataframe([])
    assert empty_df.empty
    assert list(empty_df.columns) == CANONICAL_COLUMNS

    csv_path = tmp_path / "nested" / "empty_catalog.csv"
    out_csv = export_catalog_csv([], csv_path)
    assert out_csv == csv_path
    loaded_empty = pd.read_csv(out_csv)
    assert loaded_empty.empty
    assert list(loaded_empty.columns) == CANONICAL_COLUMNS

    short_csv = tmp_path / "shortlist" / "empty_shortlist.csv"
    short_json = tmp_path / "shortlist" / "empty_shortlist.json"
    c_out, j_out = export_raman_shortlist([], short_csv, short_json)
    assert c_out.exists() and j_out.exists()
    assert list(pd.read_csv(c_out).columns) == CANONICAL_COLUMNS

    payload = json.loads(j_out.read_text(encoding="utf-8"))
    assert payload == {"num_candidates": 0, "metadata": {}, "candidates": []}


def test_exports_populated_csv_and_strict_json_roundtrip(tmp_path: Path) -> None:
    """Populated CSV and JSON exports round-trip with 0 NaNs on required cols and strict JSON."""
    cfg = AnalysisConfig()
    unet_rec = _make_flake_record(
        flake_id="tile01_c1_001",
        model_name="unet",
        predictive_entropy=0.042,
        raman_priority_score=0.91,
    )
    gmm_rec = _make_flake_record(
        flake_id="tile02_c1_001",
        image_id="tile02",
        model_name="contrast_gmm",
        predictive_entropy=None,
        raman_priority_score=0.83,
    )

    # Full unranked catalog CSV round-trip
    catalog_csv = tmp_path / "catalog.csv"
    export_catalog_csv([unet_rec, gmm_rec], catalog_csv)
    cat_df = pd.read_csv(catalog_csv)
    assert list(cat_df.columns) == CANONICAL_COLUMNS
    assert len(cat_df) == 2
    assert int(cat_df[NON_OPTIONAL_COLUMNS].isna().sum().sum()) == 0
    assert cat_df.loc[0, "flake_id"] == "tile01_c1_001"
    assert cat_df.loc[0, "predictive_entropy"] == pytest.approx(0.042)
    assert pd.isna(cat_df.loc[1, "predictive_entropy"])
    assert cat_df["rank"].isna().all()

    # Ranked Raman shortlist CSV + strictly finite JSON round-trip
    ranked = rank_raman_candidates([gmm_rec, unet_rec], config=cfg)
    short_csv = tmp_path / "raman_shortlist.csv"
    short_json = tmp_path / "raman_shortlist.json"
    metadata = {
        "model": "mixed",
        "config": cfg,
        "output_dir": tmp_path,
        "pixel_counts": np.array([1000, 1000], dtype=np.int64),
    }
    export_raman_shortlist(ranked, short_csv, short_json, metadata=metadata)

    # CSV verification: 0 NaNs on all non-optional columns and rank
    short_df = pd.read_csv(short_csv)
    assert list(short_df.columns) == CANONICAL_COLUMNS
    assert len(short_df) == 2
    assert int(short_df[NON_OPTIONAL_COLUMNS + ["rank"]].isna().sum().sum()) == 0
    assert list(short_df["flake_id"]) == ["tile01_c1_001", "tile02_c1_001"]
    assert list(short_df["rank"]) == [1, 2]
    assert bool(short_df.loc[0, "touches_border"]) is False
    assert float(short_df.loc[0, "area_um2"]) == pytest.approx(unet_rec.area_um2)

    # Strictly finite JSON verification (reject NaN/Infinity tokens at parse & dump time)
    raw_json = short_json.read_text(encoding="utf-8")

    def _forbid_nonfinite(token: str) -> Any:
        raise ValueError(f"Unexpected non-finite JSON token: {token}")

    parsed = json.loads(raw_json, parse_constant=_forbid_nonfinite)
    json.dumps(parsed, allow_nan=False)

    assert parsed["num_candidates"] == 2
    assert parsed["metadata"]["model"] == "mixed"
    assert parsed["metadata"]["pixel_counts"] == [1000, 1000]
    assert parsed["metadata"]["config"]["pixel_size_um"] == pytest.approx(0.387)
    assert [c["flake_id"] for c in parsed["candidates"]] == [
        "tile01_c1_001",
        "tile02_c1_001",
    ]
    assert [c["rank"] for c in parsed["candidates"]] == [1, 2]
    assert parsed["candidates"][0]["predictive_entropy"] == pytest.approx(0.042)
    assert parsed["candidates"][1]["predictive_entropy"] is None


def test_export_rejects_nonfinite_values_in_record_or_metadata(tmp_path: Path) -> None:
    """Strictly finite JSON/DataFrame export rejects NaN/Inf in records and metadata."""
    bad_rec = _make_flake_record(cleanliness_score=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        flakes_to_dataframe([bad_rec])

    good_rec = _make_flake_record(rank=1)
    with pytest.raises(ValueError, match="Non-finite"):
        export_raman_shortlist(
            [good_rec],
            tmp_path / "bad_meta.csv",
            tmp_path / "bad_meta.json",
            metadata={"score": float("inf")},
        )
