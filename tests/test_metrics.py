"""Unit tests for shared pixel-level and flake-level evaluation metrics."""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from graphene_pipeline.metrics import (
    DEFAULT_CLASS_NAMES,
    FlakeDetectionEvaluator,
    SegmentationConfusionMatrix,
    format_metrics_markdown,
)


def _assert_no_nan_recursive(obj: object) -> None:
    """Assert no floating-point NaN or Inf exists anywhere in a nested metrics dict."""
    if isinstance(obj, dict):
        for val in obj.values():
            _assert_no_nan_recursive(val)
    elif isinstance(obj, list):
        for val in obj:
            _assert_no_nan_recursive(val)
    elif isinstance(obj, float):
        assert np.isfinite(obj), f"Found non-finite float value: {obj}"


def _make_rect_mask(
    shape: tuple[int, int], r0: int, c0: int, r1: int, c1: int
) -> np.ndarray:
    """Create a 2D boolean mask with a single filled axis-aligned rectangle."""
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


# ---------------------------------------------------------------------------
# 1. Exact hand-calculated pixel metrics
# ---------------------------------------------------------------------------


def test_segmentation_confusion_matrix_hand_calculated() -> None:
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[6, :] = 1
    gt[7, :] = 2
    gt[8, :] = 3
    gt[9, :] = 4

    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[5, 6:8] = 1   # 2 px FP for class 1 (from bg)
    pred[5, 8:10] = 2  # 2 px FP for class 2 (from bg)
    pred[6, 0:8] = 1   # 8 px TP for class 1, 2 px FN -> bg
    pred[7, 0:5] = 2   # 5 px TP for class 2
    pred[7, 5:10] = 3  # 5 px FN for class 2 -> FP for class 3
    pred[8, :] = 3     # 10 px TP for class 3
    pred[9, 0:4] = 4   # 4 px TP for class 4, 6 px FN -> bg

    cm = SegmentationConfusionMatrix(num_classes=5)
    cm.update(pred, gt)
    res = cm.compute()

    expected_matrix = [
        [56, 2, 2, 0, 0],
        [2, 8, 0, 0, 0],
        [0, 0, 5, 5, 0],
        [0, 0, 0, 10, 0],
        [6, 0, 0, 0, 4],
    ]
    assert res["confusion_matrix"] == expected_matrix
    assert np.array_equal(cm.matrix, np.array(expected_matrix, dtype=np.int64))
    assert res["num_images"] == 1
    assert res["total_pixels"] == 100
    assert res["pixel_accuracy"] == pytest.approx(0.83)

    expected_per_class = {
        "0": (60, 64, 56, 8, 4, 56 / 68, 112 / 124, 56 / 64, 56 / 60),
        "1": (10, 10, 8, 2, 2, 8 / 12, 16 / 20, 8 / 10, 8 / 10),
        "2": (10, 7, 5, 2, 5, 5 / 12, 10 / 17, 5 / 7, 5 / 10),
        "3": (10, 15, 10, 5, 0, 10 / 15, 20 / 25, 10 / 15, 10 / 10),
        "4": (10, 4, 4, 0, 6, 4 / 10, 8 / 14, 4 / 4, 4 / 10),
    }
    for cid_str, (sup, ppx, tp, fp, fn, iou, dice, prec, rec) in expected_per_class.items():
        entry = res["per_class"][cid_str]
        assert entry["class_id"] == int(cid_str)
        assert entry["name"] == DEFAULT_CLASS_NAMES[int(cid_str)]
        assert entry["support_px"] == sup
        assert entry["pred_px"] == ppx
        assert entry["tp"] == tp
        assert entry["fp"] == fp
        assert entry["fn"] == fn
        assert entry["iou"] == pytest.approx(iou)
        assert entry["dice"] == pytest.approx(dice)
        assert entry["precision"] == pytest.approx(prec)
        assert entry["recall"] == pytest.approx(rec)
        assert entry["is_present"] is True

    fg_cids = ["1", "2", "3", "4"]
    all_cids = ["0", "1", "2", "3", "4"]
    for metric_name in ("iou", "dice", "precision", "recall"):
        assert res["foreground_macro"][metric_name] == pytest.approx(
            np.mean([res["per_class"][c][metric_name] for c in fg_cids])
        )
        assert res["all_class_macro"][metric_name] == pytest.approx(
            np.mean([res["per_class"][c][metric_name] for c in all_cids])
        )
    assert res["foreground_macro"]["num_present_classes"] == 4
    assert res["all_class_macro"]["num_present_classes"] == 5

    # Strict JSON round-trip check (disallowing NaN/Infinity)
    encoded = json.dumps(res, allow_nan=False)
    assert json.loads(encoded) == res


# ---------------------------------------------------------------------------
# 2. Streaming multi-image equivalence
# ---------------------------------------------------------------------------


def test_confusion_matrix_streaming_equivalence_and_reset() -> None:
    rng = np.random.default_rng(42)
    gt_a = rng.integers(0, 5, size=(64, 48), dtype=np.int32)
    pred_a = rng.integers(0, 5, size=(64, 48), dtype=np.int32)
    gt_b = rng.integers(0, 5, size=(64, 52), dtype=np.uint8)
    pred_b = rng.integers(0, 5, size=(64, 52), dtype=np.uint8)

    stream_cm = SegmentationConfusionMatrix(num_classes=5)
    stream_cm.update(pred_a, gt_a)
    stream_cm.update(pred_b, gt_b)
    stream_res = stream_cm.compute()

    combined_cm = SegmentationConfusionMatrix(num_classes=5)
    combined_cm.update(np.hstack([pred_a, pred_b]), np.hstack([gt_a, gt_b]))
    combined_res = combined_cm.compute()

    assert stream_res["confusion_matrix"] == combined_res["confusion_matrix"]
    assert stream_res["per_class"] == combined_res["per_class"]
    assert stream_res["foreground_macro"] == combined_res["foreground_macro"]
    assert stream_res["all_class_macro"] == combined_res["all_class_macro"]
    assert stream_res["pixel_accuracy"] == pytest.approx(combined_res["pixel_accuracy"])
    assert stream_res["num_images"] == 2
    assert combined_res["num_images"] == 1

    # Reset zeroes state cleanly
    stream_cm.reset()
    assert stream_cm.num_images == 0
    assert int(stream_cm.matrix.sum()) == 0


def test_flake_evaluator_streaming_equivalence() -> None:
    # Two frames separated cleanly with padding when stacked horizontally
    gt_a = np.zeros((60, 60), dtype=np.uint8)
    pred_a = np.zeros((60, 60), dtype=np.uint8)
    prob_a = np.zeros((5, 60, 60), dtype=np.float32)

    # Frame A: 1 TP (class 1, conf=0.9) and 1 FP (class 1, conf=0.4)
    gt_a[5:25, 5:25] = 1       # 400 px
    pred_a[5:25, 5:25] = 1     # exact TP
    prob_a[1, 5:25, 5:25] = 0.9
    pred_a[35:55, 35:55] = 1   # 400 px FP
    prob_a[1, 35:55, 35:55] = 0.4

    gt_b = np.zeros((60, 60), dtype=np.uint8)
    pred_b = np.zeros((60, 60), dtype=np.uint8)
    prob_b = np.zeros((5, 60, 60), dtype=np.float32)

    # Frame B: 1 TP (class 1, conf=0.8) and 1 FN (class 2)
    gt_b[10:30, 10:30] = 1     # 400 px
    pred_b[10:30, 10:30] = 1   # exact TP
    prob_b[1, 10:30, 10:30] = 0.8
    gt_b[35:55, 5:25] = 2      # 400 px FN for class 2

    ev_stream = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.5, min_area_px=200)
    ev_stream.update(pred_a, gt_a, prob_map=prob_a)
    ev_stream.update(pred_b, gt_b, prob_map=prob_b)
    res_stream = ev_stream.compute()

    # Combine with a 4-px background buffer column so components stay separate
    pad_mask = np.zeros((60, 4), dtype=np.uint8)
    pad_prob = np.zeros((5, 60, 4), dtype=np.float32)
    ev_combined = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.5, min_area_px=200)
    ev_combined.update(
        np.hstack([pred_a, pad_mask, pred_b]),
        np.hstack([gt_a, pad_mask, gt_b]),
        prob_map=np.concatenate([prob_a, pad_prob, prob_b], axis=2),
    )
    res_combined = ev_combined.compute()

    assert res_stream["per_class"] == res_combined["per_class"]
    assert res_stream["foreground_macro"] == res_combined["foreground_macro"]
    assert res_stream["num_images"] == 2
    assert res_stream["per_class"]["1"]["pr_auc"] == pytest.approx(1.0)
    assert res_stream["per_class"]["2"]["fn"] == 1
    assert res_stream["per_class"]["2"]["recall"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. Zero-division edge cases (no NaNs, no warnings)
# ---------------------------------------------------------------------------


def test_zero_division_edge_cases_no_nans_no_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # (a) Empty evaluators before any update
        cm_empty = SegmentationConfusionMatrix(num_classes=5)
        ev_empty = FlakeDetectionEvaluator(num_classes=5, min_area_px=200)
        res_cm_empty = cm_empty.compute()
        res_ev_empty = ev_empty.compute()
        _assert_no_nan_recursive(res_cm_empty)
        _assert_no_nan_recursive(res_ev_empty)
        assert res_cm_empty["pixel_accuracy"] == 0.0
        assert res_cm_empty["foreground_macro"]["iou"] == 0.0
        assert res_cm_empty["foreground_macro"]["num_present_classes"] == 0
        assert res_ev_empty["foreground_macro"]["f1"] == 0.0
        assert res_ev_empty["foreground_macro"]["pr_auc"] == 0.0
        assert res_ev_empty["foreground_macro"]["num_present_classes"] == 0

        # (b) All-background image
        zeros = np.zeros((40, 40), dtype=np.uint8)
        cm_bg = SegmentationConfusionMatrix(num_classes=5)
        ev_bg = FlakeDetectionEvaluator(num_classes=5, min_area_px=100)
        cm_bg.update(zeros, zeros)
        ev_bg.update(zeros, zeros)
        res_cm_bg = cm_bg.compute()
        res_ev_bg = ev_bg.compute()
        _assert_no_nan_recursive(res_cm_bg)
        _assert_no_nan_recursive(res_ev_bg)
        assert res_cm_bg["pixel_accuracy"] == pytest.approx(1.0)
        assert res_cm_bg["per_class"]["0"]["iou"] == pytest.approx(1.0)
        assert res_cm_bg["foreground_macro"]["iou"] == 0.0
        assert res_cm_bg["foreground_macro"]["num_present_classes"] == 0
        assert res_cm_bg["all_class_macro"]["iou"] == pytest.approx(1.0)
        assert res_cm_bg["all_class_macro"]["num_present_classes"] == 1
        assert res_ev_bg["foreground_macro"]["pr_auc"] == 0.0

        # (c) Missing classes in GT (only class 1 present, predicted perfectly)
        gt_partial = np.zeros((40, 40), dtype=np.uint8)
        gt_partial[10:25, 10:25] = 1  # 225 px
        cm_partial = SegmentationConfusionMatrix(num_classes=5)
        ev_partial = FlakeDetectionEvaluator(num_classes=5, min_area_px=100)
        cm_partial.update(gt_partial, gt_partial)
        ev_partial.update(gt_partial, gt_partial)
        res_cm_p = cm_partial.compute()
        res_ev_p = ev_partial.compute()
        _assert_no_nan_recursive(res_cm_p)
        _assert_no_nan_recursive(res_ev_p)
        assert res_cm_p["per_class"]["2"]["iou"] == 0.0
        assert res_cm_p["per_class"]["2"]["is_present"] is False
        assert res_cm_p["foreground_macro"]["iou"] == pytest.approx(1.0)
        assert res_cm_p["foreground_macro"]["num_present_classes"] == 1
        assert res_ev_p["foreground_macro"]["f1"] == pytest.approx(1.0)
        assert res_ev_p["foreground_macro"]["pr_auc"] == pytest.approx(1.0)
        assert res_ev_p["foreground_macro"]["num_present_classes"] == 1

        # (d) GT has class 1, prediction is empty (all background / pred_instances=[])
        cm_miss = SegmentationConfusionMatrix(num_classes=5)
        ev_miss = FlakeDetectionEvaluator(num_classes=5, min_area_px=100)
        cm_miss.update(zeros, gt_partial)
        ev_miss.update(gt_partial, gt_partial, pred_instances=[])  # explicit empty list
        res_cm_m = cm_miss.compute()
        res_ev_m = ev_miss.compute()
        _assert_no_nan_recursive(res_cm_m)
        _assert_no_nan_recursive(res_ev_m)
        assert res_cm_m["per_class"]["1"]["iou"] == 0.0
        assert res_cm_m["per_class"]["1"]["precision"] == 0.0
        assert res_cm_m["per_class"]["1"]["recall"] == 0.0
        assert res_ev_m["per_class"]["1"]["pred_flakes"] == 0
        assert res_ev_m["per_class"]["1"]["fn"] == 1
        assert res_ev_m["per_class"]["1"]["pr_auc"] == 0.0

        # (e) Missing class in GT, falsely hallucinated in Pred -> penalizes macro
        pred_fp = gt_partial.copy()
        pred_fp[26:38, 26:38] = 3  # 144 px hallucinated class 3
        cm_fp = SegmentationConfusionMatrix(num_classes=5)
        ev_fp = FlakeDetectionEvaluator(num_classes=5, min_area_px=100)
        cm_fp.update(pred_fp, gt_partial)
        ev_fp.update(pred_fp, gt_partial)
        res_cm_fp = cm_fp.compute()
        res_ev_fp = ev_fp.compute()
        _assert_no_nan_recursive(res_cm_fp)
        _assert_no_nan_recursive(res_ev_fp)
        assert res_cm_fp["per_class"]["3"]["is_present"] is True
        assert res_cm_fp["foreground_macro"]["num_present_classes"] == 2
        assert res_cm_fp["foreground_macro"]["iou"] == pytest.approx(0.5)
        assert res_ev_fp["per_class"]["3"]["fp"] == 1
        assert res_ev_fp["per_class"]["3"]["pr_auc"] == 0.0
        assert res_ev_fp["foreground_macro"]["num_present_classes"] == 2
        assert res_ev_fp["foreground_macro"]["f1"] == pytest.approx(0.5)

        assert len(caught) == 0, f"Unexpected warnings raised: {[str(w.message) for w in caught]}"


# ---------------------------------------------------------------------------
# 4. Input validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pred,gt,match",
    [
        (np.zeros((16, 16), dtype=np.uint8), np.zeros((16, 17), dtype=np.uint8), "shape"),
        (np.zeros((16,), dtype=np.uint8), np.zeros((16,), dtype=np.uint8), "2D"),
        (np.zeros((1, 16, 16), dtype=np.uint8), np.zeros((1, 16, 16), dtype=np.uint8), "2D"),
        (np.zeros((0, 16), dtype=np.uint8), np.zeros((0, 16), dtype=np.uint8), "non-empty"),
        (np.zeros((16, 16), dtype=np.float32), np.zeros((16, 16), dtype=np.uint8), "integer"),
        (np.zeros((16, 16), dtype=np.uint8), np.zeros((16, 16), dtype=bool), "integer"),
        (np.full((16, 16), 5, dtype=np.uint8), np.zeros((16, 16), dtype=np.uint8), "pred_mask"),
        (np.full((16, 16), -1, dtype=np.int32), np.zeros((16, 16), dtype=np.int32), "pred_mask"),
        (np.zeros((16, 16), dtype=np.uint8), np.full((16, 16), 5, dtype=np.uint8), "gt_mask"),
        (np.zeros((16, 16), dtype=np.int32), np.full((16, 16), -2, dtype=np.int32), "gt_mask"),
    ],
)
def test_mask_validation_errors(pred: np.ndarray, gt: np.ndarray, match: str) -> None:
    cm = SegmentationConfusionMatrix(num_classes=5)
    ev = FlakeDetectionEvaluator(num_classes=5, min_area_px=10)
    with pytest.raises(ValueError, match=match):
        cm.update(pred, gt)
    with pytest.raises(ValueError, match=match):
        ev.update(pred, gt)


def test_constructor_and_extra_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        SegmentationConfusionMatrix(num_classes=0)
    with pytest.raises(ValueError, match="num_classes"):
        SegmentationConfusionMatrix(num_classes=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="iou_threshold"):
        FlakeDetectionEvaluator(iou_threshold=0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        FlakeDetectionEvaluator(iou_threshold=1.5)
    with pytest.raises(ValueError, match="iou_threshold"):
        FlakeDetectionEvaluator(iou_threshold=float("nan"))
    with pytest.raises(ValueError, match="min_area_px"):
        FlakeDetectionEvaluator(min_area_px=-1)
    with pytest.raises(ValueError, match="connectivity"):
        FlakeDetectionEvaluator(connectivity=3)

    ev = FlakeDetectionEvaluator(num_classes=5, min_area_px=10)
    mask = np.zeros((20, 20), dtype=np.uint8)

    # Invalid prob_map shapes & values
    with pytest.raises(ValueError, match="prob_map"):
        ev.update(mask, mask, prob_map=np.zeros((4, 20, 20), dtype=np.float32))
    bad_probs = np.zeros((5, 20, 20), dtype=np.float32)
    bad_probs[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ev.update(mask, mask, prob_map=bad_probs)
    with pytest.raises(ValueError, match="prob_map"):
        ev.update(mask, mask, prob_map=np.zeros((5, 20, 20), dtype=bool))

    # Invalid pred_instances payloads
    with pytest.raises(ValueError, match="class_id"):
        ev.update(mask, mask, pred_instances=[{"bbox": (0, 0, 5, 5), "mask_crop": np.ones((5, 5), bool)}])
    with pytest.raises(ValueError, match="class_id"):
        ev.update(mask, mask, pred_instances=[{"class_id": 5, "bbox": (0, 0, 5, 5), "mask_crop": np.ones((5, 5), bool)}])
    with pytest.raises(ValueError, match="out of bounds"):
        ev.update(mask, mask, pred_instances=[{"class_id": 1, "bbox": (0, 0, 25, 5), "mask_crop": np.ones((25, 5), bool)}])
    with pytest.raises(ValueError, match="does not match bbox"):
        ev.update(mask, mask, pred_instances=[{"class_id": 1, "bbox": (0, 0, 5, 5), "mask_crop": np.ones((4, 5), bool)}])
    with pytest.raises(ValueError, match="confidence"):
        ev.update(mask, mask, pred_instances=[{"class_id": 1, "confidence": float("nan"), "bbox": (0, 0, 5, 5), "mask_crop": np.ones((5, 5), bool)}])


# ---------------------------------------------------------------------------
# 5. Flake-level 1-to-1 greedy matching, min_area_px, IoU threshold, & PR-AUC
# ---------------------------------------------------------------------------


def test_flake_matching_duplicate_predictions_and_class_separation() -> None:
    gt = np.zeros((100, 100), dtype=np.uint8)
    gt[10:30, 10:30] = 1  # 400 px GT flake of class 1
    gt[60:80, 60:80] = 2  # 400 px GT flake of class 2
    empty_pred = np.zeros_like(gt)

    # Duplicate predictions on the exact same class-1 GT flake + wrong-class prediction on class-2 GT
    instances = [
        {
            "class_id": 1,
            "confidence": 0.95,
            "bbox": (10, 10, 30, 30),
            "mask_crop": np.ones((20, 20), dtype=bool),
        },
        {
            "class_id": 1,
            "confidence": 0.60,
            "bbox": (10, 10, 30, 30),
            "mask_crop": np.ones((20, 20), dtype=bool),
        },
        {
            # Overlaps GT class 2 perfectly, but predicted as class 1 -> FP for class 1, FN for class 2
            "class_id": 1,
            "confidence": 0.20,
            "bbox": (60, 60, 80, 80),
            "binary_mask": np.ones((20, 20), dtype=bool),
        },
    ]

    ev = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev.update(empty_pred, gt, pred_instances=instances)
    res = ev.compute()

    c1 = res["per_class"]["1"]
    assert c1["gt_flakes"] == 1
    assert c1["pred_flakes"] == 3
    assert c1["tp"] == 1
    assert c1["fp"] == 2
    assert c1["fn"] == 0
    assert c1["precision"] == pytest.approx(1 / 3)
    assert c1["recall"] == pytest.approx(1.0)
    assert c1["f1"] == pytest.approx(0.5)
    # Highest confidence (0.95) is the sole TP -> perfect ranking -> AP = 1.0
    assert c1["pr_auc"] == pytest.approx(1.0)

    c2 = res["per_class"]["2"]
    assert c2["gt_flakes"] == 1
    assert c2["pred_flakes"] == 0
    assert c2["tp"] == 0
    assert c2["fn"] == 1
    assert c2["pr_auc"] == 0.0


def test_flake_iou_threshold_boundary_and_min_area_filtering() -> None:
    # GT flake: 10 x 20 = 200 px at rows [10, 20), cols [10, 30)
    gt = np.zeros((60, 80), dtype=np.uint8)
    gt[10:20, 10:30] = 1

    # Add sub-threshold GT speckle: 199 px (< 200) -> MUST be ignored
    gt[40:50, 10:30] = 1
    gt[49, 29] = 0  # area = 200 - 1 = 199 px

    # Case A: exact IoU == 0.50 (100 px overlap on a 200 px GT, pred is 100 px inside GT? No,
    # pred must also be >= 200 px! Use pred of 200 px shifted so inter = 134? Easier:
    # GT = 200 px (10x20), Pred = 200 px (10x20): inter / (400 - inter) = 0.5 -> inter = 400/3 (not int).
    # Instead use GT = 10x30 = 300 px (area 300) and Pred = 10x30 = 300 px:
    # inter = 200 -> union = 300 + 300 - 200 = 400 -> IoU = 200/400 = 0.50 EXACTLY!
    gt_exact = np.zeros((60, 80), dtype=np.uint8)
    gt_exact[10:20, 10:40] = 1  # 10 x 30 = 300 px
    gt_exact[40:50, 10:30] = 1  # 200 px...
    gt_exact[49, 29] = 0        # ...minus 1 -> 199 px GT speckle (filtered out!)

    # Pred 1: shifted by 10 cols -> cols [20, 50): inter = 10x20 = 200, union = 400 -> IoU = 0.50 exact
    pred_at_thresh = np.zeros((60, 80), dtype=np.uint8)
    pred_at_thresh[10:20, 20:50] = 1
    # Add sub-threshold predicted speckle of 199 px -> MUST be ignored
    pred_at_thresh[40:50, 50:70] = 1
    pred_at_thresh[49, 69] = 0  # 199 px

    ev_at = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_at.update(pred_at_thresh, gt_exact)
    res_at = ev_at.compute()["per_class"]["1"]
    assert res_at["gt_flakes"] == 1
    assert res_at["pred_flakes"] == 1
    assert res_at["tp"] == 1
    assert res_at["fp"] == 0
    assert res_at["fn"] == 0

    # Pred 2: remove 1 pixel from overlap -> inter = 199, area = 299 -> union = 300 + 299 - 199 = 400 -> IoU = 0.4975 < 0.50
    pred_below_thresh = pred_at_thresh.copy()
    pred_below_thresh[10, 20] = 0

    ev_below = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_below.update(pred_below_thresh, gt_exact)
    res_below = ev_below.compute()["per_class"]["1"]
    assert res_below["gt_flakes"] == 1
    assert res_below["pred_flakes"] == 1
    assert res_below["tp"] == 0
    assert res_below["fp"] == 1
    assert res_below["fn"] == 1

    # Boundary check: flake of EXACTLY min_area_px (200 px) IS retained
    gt_min = np.zeros((40, 40), dtype=np.uint8)
    gt_min[5:15, 5:25] = 2  # 10 x 20 = 200 px exact
    ev_min = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_min.update(gt_min, gt_min)
    res_min = ev_min.compute()["per_class"]["2"]
    assert res_min["gt_flakes"] == 1
    assert res_min["tp"] == 1


def test_flake_pr_auc_exact_ranking_and_prob_map_extraction() -> None:
    shape = (100, 100)
    gt = np.zeros(shape, dtype=np.uint8)
    # 2 GT flakes of class 1
    gt[5:25, 5:25] = 1    # GT #1 (400 px)
    gt[5:25, 50:70] = 1   # GT #2 (400 px)

    # Pred mask has 2 TPs + 1 FP (all 400 px)
    pred = gt.copy()
    pred[55:75, 5:25] = 1  # FP (400 px)

    # (a) Perfect ranking via prob_map: TPs get 0.95 & 0.85, FP gets 0.25 -> AP = 1.0
    probs_perfect = np.zeros((5, *shape), dtype=np.float32)
    probs_perfect[1, 5:25, 5:25] = 0.95
    probs_perfect[1, 5:25, 50:70] = 0.85
    probs_perfect[1, 55:75, 5:25] = 0.25

    ev_perf = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_perf.update(pred, gt, prob_map=probs_perfect)
    res_perf = ev_perf.compute()["per_class"]["1"]
    assert res_perf["tp"] == 2
    assert res_perf["fp"] == 1
    assert res_perf["pr_auc"] == pytest.approx(1.0)

    # (b) Inverted ranking via prob_map: FP gets 0.95, TPs get 0.80 & 0.70
    # k=1 (FP, 0.95): R=0.0, P=0.0 -> 0
    # k=2 (TP, 0.80): R=0.5, P=0.5 -> 0.25
    # k=3 (TP, 0.70): R=1.0, P=2/3 -> 1/3
    # Exact AP = 0.25 + 1/3 = 7/12, identical to sklearn.metrics.average_precision_score
    probs_inv = np.zeros((5, *shape), dtype=np.float32)
    probs_inv[1, 55:75, 5:25] = 0.95
    probs_inv[1, 5:25, 5:25] = 0.80
    probs_inv[1, 5:25, 50:70] = 0.70

    ev_inv = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_inv.update(pred, gt, prob_map=probs_inv)
    res_inv = ev_inv.compute()["per_class"]["1"]
    expected_inv_ap = float(average_precision_score([0, 1, 1], [0.95, 0.80, 0.70]))
    assert expected_inv_ap == pytest.approx(7.0 / 12.0)
    assert res_inv["pr_auc"] == pytest.approx(expected_inv_ap)
    assert res_inv["pr_auc"] < 1.0

    # (c) Partial recall: 4 GT flakes, only 2 matched + 1 FP -> scores [(0.9, TP), (0.8, FP), (0.7, TP)]
    # k=1: R=0.25, P=1.0 -> 0.25; k=2: R=0.25, P=0.5 -> 0; k=3: R=0.50, P=2/3 -> 1/6 => AP = 5/12
    gt_4 = gt.copy()
    gt_4[55:75, 50:70] = 1  # GT #3 (missed)
    gt_4[78:98, 78:98] = 1  # GT #4 (missed)
    instances_partial = [
        {"class_id": 1, "confidence": 0.9, "mask": _make_rect_mask(shape, 5, 5, 25, 25)},
        {"class_id": 1, "confidence": 0.8, "mask": _make_rect_mask(shape, 55, 5, 75, 25)},
        {"class_id": 1, "confidence": 0.7, "mask": _make_rect_mask(shape, 5, 50, 25, 70)},
    ]
    ev_part = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_part.update(np.zeros_like(gt_4), gt_4, pred_instances=instances_partial)
    res_part = ev_part.compute()["per_class"]["1"]
    assert res_part["gt_flakes"] == 4
    assert res_part["tp"] == 2
    assert res_part["fp"] == 1
    assert res_part["fn"] == 2
    assert res_part["pr_auc"] == pytest.approx(5.0 / 12.0)

    # (d) Tied confidences (1 TP + 1 FP both at confidence=1.0, 1 GT) -> order-invariant AP = 0.5
    gt_1 = np.zeros(shape, dtype=np.uint8)
    gt_1[5:25, 5:25] = 1
    pred_tied = gt_1.copy()
    pred_tied[55:75, 5:25] = 1
    ev_tied = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_tied.update(pred_tied, gt_1)  # default confidence = 1.0 for both
    assert ev_tied.compute()["per_class"]["1"]["pr_auc"] == pytest.approx(0.5)


def test_confidence_priority_and_equal_confidence_tie_break() -> None:
    shape = (80, 80)
    gt = np.zeros(shape, dtype=np.uint8)
    gt[10:30, 10:30] = 1  # 400 px GT

    pred_low_iou = _make_rect_mask(shape, 10, 15, 30, 35)   # inter=300, union=500 -> IoU=0.60
    pred_high_iou = _make_rect_mask(shape, 10, 10, 30, 30)  # inter=400, union=400 -> IoU=1.00

    # (a) Higher confidence takes strict priority over higher IoU:
    # 0.90 (IoU=0.60) matches GT -> TP; 0.40 (IoU=1.00) -> FP => perfect ranking AP = 1.0
    ev_prio = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_prio.update(
        np.zeros(shape, dtype=np.uint8),
        gt,
        pred_instances=[
            {"class_id": 1, "confidence": 0.40, "mask": pred_high_iou},
            {"class_id": 1, "confidence": 0.90, "mask": pred_low_iou},
            # Background class_id=0 entries are ignored cleanly
            {"class_id": 0, "confidence": 0.99, "mask": pred_high_iou},
        ],
    )
    res_prio = ev_prio.compute()["per_class"]["1"]
    assert res_prio["tp"] == 1
    assert res_prio["fp"] == 1
    assert res_prio["pr_auc"] == pytest.approx(1.0)

    # (b) Equal confidence tie-breaks deterministically by highest IoU regardless of input order
    ev_a = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_a.update(
        np.zeros(shape, dtype=np.uint8),
        gt,
        pred_instances=[
            {"class_id": 1, "confidence": 0.80, "mask": pred_low_iou},
            {"class_id": 1, "confidence": 0.80, "mask": pred_high_iou},
        ],
    )
    ev_b = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)
    ev_b.update(
        np.zeros(shape, dtype=np.uint8),
        gt,
        pred_instances=[
            {"class_id": 1, "confidence": 0.80, "mask": pred_high_iou},
            {"class_id": 1, "confidence": 0.80, "mask": pred_low_iou},
        ],
    )
    assert ev_a.compute() == ev_b.compute()
    assert ev_a.compute()["per_class"]["1"]["tp"] == 1
    assert ev_a.compute()["per_class"]["1"]["fp"] == 1

    # (c) reset() clears state cleanly
    ev_a.reset()
    assert ev_a.num_images == 0
    assert ev_a.compute()["per_class"]["1"]["gt_flakes"] == 0
    assert ev_a.compute()["per_class"]["1"]["pred_flakes"] == 0


def test_custom_num_classes_and_class_names() -> None:
    custom_names = {"0": "substrate", "1": "thin", "2": "thick"}
    gt = np.zeros((30, 30), dtype=np.uint8)
    gt[2:14, 2:14] = 1   # 144 px
    gt[16:28, 16:28] = 2  # 144 px

    cm = SegmentationConfusionMatrix(num_classes=3, class_names=custom_names)  # type: ignore[arg-type]
    ev = FlakeDetectionEvaluator(
        num_classes=3, iou_threshold=0.50, min_area_px=100, class_names=custom_names  # type: ignore[arg-type]
    )
    cm.update(gt, gt)
    ev.update(gt, gt)

    px_res = cm.compute()
    fl_res = ev.compute()
    assert px_res["per_class"]["0"]["name"] == "substrate"
    assert px_res["per_class"]["1"]["name"] == "thin"
    assert fl_res["per_class"]["2"]["name"] == "thick"
    assert len(px_res["per_class"]) == 3
    assert len(fl_res["per_class"]) == 2
    assert fl_res["foreground_macro"]["f1"] == pytest.approx(1.0)


def test_high_resolution_1920x1200_fast_execution() -> None:
    """Smoke & speed check on full 1920x1200 Zenodo microscopy frame resolution."""
    gt = np.zeros((1200, 1920), dtype=np.uint8)
    pred = np.zeros((1200, 1920), dtype=np.uint8)

    # Scatter 8 flakes across all 4 layers
    for i, cid in enumerate((1, 2, 3, 4, 1, 2, 3, 4)):
        r0 = 80 + i * 120
        c0 = 100 + i * 200
        gt[r0 : r0 + 40, c0 : c0 + 50] = cid      # 2,000 px each
        pred[r0 : r0 + 40, c0 + 5 : c0 + 55] = cid  # 1,800/2,200 = 0.818 IoU

    cm = SegmentationConfusionMatrix(num_classes=5)
    ev = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=200)

    t0 = time.perf_counter()
    cm.update(pred, gt)
    ev.update(pred, gt)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    px_res = cm.compute()
    fl_res = ev.compute()
    assert fl_res["foreground_macro"]["f1"] == pytest.approx(1.0)
    assert px_res["foreground_macro"]["iou"] == pytest.approx(1800.0 / 2200.0)
    # Should finish well under 1 second even on a busy CPU
    assert elapsed_ms < 1000.0


# ---------------------------------------------------------------------------
# 6. Markdown summary formatter smoke test
# ---------------------------------------------------------------------------


def test_format_metrics_markdown_smoke() -> None:
    gt = np.zeros((40, 40), dtype=np.uint8)
    gt[5:25, 5:25] = 1
    gt[5:25, 25:38] = 2

    cm = SegmentationConfusionMatrix(num_classes=5)
    ev = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.50, min_area_px=100)
    cm.update(gt, gt)
    ev.update(gt, gt)

    md = format_metrics_markdown(cm.compute(), ev.compute(), latency_ms=12.5)
    assert "| Class |" in md
    assert "background" in md
    assert "1L_monolayer" in md
    assert "2L_bilayer" in md
    assert "**Foreground Macro**" in md
    assert "**All-Class Macro**" in md
    assert "Pixel Accuracy" in md
    assert "12.50 ms/img" in md
    assert "80.00 FPS" in md

    md_no_latency = format_metrics_markdown(cm.compute(), ev.compute(), latency_ms=None)
    assert "Latency" not in md_no_latency

    with pytest.raises(ValueError, match="latency_ms"):
        format_metrics_markdown(cm.compute(), ev.compute(), latency_ms=-1.0)
