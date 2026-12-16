"""Shared pixel-level and flake-level evaluation metrics for graphene segmentation.

Provides streaming, low-memory evaluators usable identically by both the physics-based
Contrast-GMM baseline (Step 2) and the PyTorch U-Net model (Step 3):

- :class:`SegmentationConfusionMatrix`: O(1)-memory ``num_classes x num_classes``
  confusion matrix accumulated in ``int64`` across arbitrary numbers of full-resolution
  microscopy frames, reporting per-class IoU, Dice (F1), Precision, Recall,
  foreground-only macro averages (excluding background class 0), all-class macro
  averages, and overall pixel accuracy.
- :class:`FlakeDetectionEvaluator`: Connected-component flake-level matcher using fast
  bounding-box-cropped IoU and greedy 1-to-1 confidence-ranked matching per foreground
  class, reporting per-class and foreground-macro Precision, Recall, F1, and PR-AUC
  (Average Precision).
- :func:`format_metrics_markdown`: GitHub-Flavored Markdown summary table formatter for
  CLI logs and benchmark reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from skimage.measure import label as connected_components
from skimage.measure import regionprops

__all__ = [
    "DEFAULT_CLASS_NAMES",
    "SegmentationConfusionMatrix",
    "FlakeDetectionEvaluator",
    "format_metrics_markdown",
]

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "1L_monolayer",
    2: "2L_bilayer",
    3: "3L_trilayer",
    4: "4L_quadlayer",
}


@dataclass(slots=True)
class _FlakeInstance:
    """Lightweight bounding-box-cropped representation of a single flake instance."""

    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col)
    mask_crop: np.ndarray  # 2D bool array of shape (max_row - min_row, max_col - min_col)
    area: int


def _validate_positive_int(value: int, name: str, *, min_value: int = 1) -> int:
    """Validate that an integer parameter is not boolean and satisfies >= min_value."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {int_val}.")
    return int_val


def _validate_iou_threshold(iou_threshold: float) -> float:
    """Validate that IoU threshold is a finite float in (0.0, 1.0]."""
    if (
        isinstance(iou_threshold, (bool, np.bool_))
        or not isinstance(iou_threshold, (int, float, np.number))
        or not np.isfinite(iou_threshold)
    ):
        raise ValueError(
            f"iou_threshold must be a finite number in (0, 1], got {iou_threshold!r}."
        )
    val = float(iou_threshold)
    if val <= 0.0 or val > 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {val}.")
    return val


def _resolve_class_names(
    num_classes: int, class_names: dict[int, str] | None
) -> dict[int, str]:
    """Normalize and complete a ``{class_id: name}`` mapping for ``0..num_classes-1``."""
    defaults = (
        dict(DEFAULT_CLASS_NAMES)
        if num_classes == len(DEFAULT_CLASS_NAMES)
        else {0: "background", **{cid: f"class_{cid}" for cid in range(1, num_classes)}}
    )
    if class_names is None:
        return defaults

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


def _validate_mask_pair(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching 2D non-empty integer segmentation masks in ``[0, num_classes)``."""
    pred = np.asarray(pred_mask)
    gt = np.asarray(gt_mask)

    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError(
            f"Expected 2D segmentation masks of shape (H, W), got "
            f"pred.shape={pred.shape} and gt.shape={gt.shape}."
        )
    if pred.shape != gt.shape:
        raise ValueError(
            f"Mask shape mismatch: pred.shape={pred.shape} != gt.shape={gt.shape}."
        )
    if pred.shape[0] == 0 or pred.shape[1] == 0:
        raise ValueError(
            f"Mask spatial dimensions must be non-empty, got shape {pred.shape}."
        )
    if not np.issubdtype(pred.dtype, np.integer):
        raise ValueError(
            f"pred_mask must have an integer dtype, got dtype {pred.dtype}."
        )
    if not np.issubdtype(gt.dtype, np.integer):
        raise ValueError(f"gt_mask must have an integer dtype, got dtype {gt.dtype}.")

    pred_min, pred_max = int(pred.min()), int(pred.max())
    if pred_min < 0 or pred_max >= num_classes:
        raise ValueError(
            f"pred_mask labels must lie in [0, {num_classes - 1}], "
            f"got range [{pred_min}, {pred_max}]."
        )
    gt_min, gt_max = int(gt.min()), int(gt.max())
    if gt_min < 0 or gt_max >= num_classes:
        raise ValueError(
            f"gt_mask labels must lie in [0, {num_classes - 1}], "
            f"got range [{gt_min}, {gt_max}]."
        )
    return pred, gt


def _validate_prob_map(
    prob_map: np.ndarray,
    num_classes: int,
    spatial_shape: tuple[int, int],
) -> np.ndarray:
    """Validate class probability map of shape ``(num_classes, H, W)``."""
    probs = np.asarray(prob_map)
    expected_shape = (num_classes, spatial_shape[0], spatial_shape[1])
    if probs.shape != expected_shape:
        raise ValueError(
            f"prob_map shape mismatch: expected {expected_shape}, got {probs.shape}."
        )
    if not (np.issubdtype(probs.dtype, np.floating) or np.issubdtype(probs.dtype, np.integer)):
        raise ValueError(
            f"prob_map must have a real numeric dtype, got dtype {probs.dtype}."
        )
    probs_f = probs.astype(np.float32, copy=False)
    if not np.isfinite(probs_f).all():
        raise ValueError("prob_map must contain only finite values (no NaN or Inf).")
    return probs_f


def _safe_div(num: float, den: float) -> float:
    """Return ``num / den`` when ``den > 0``, else ``0.0``."""
    return float(num / den) if den > 0.0 else 0.0


def _bbox_cropped_iou(inst_a: _FlakeInstance, inst_b: _FlakeInstance) -> float:
    """Compute exact pixel IoU between two instances using only their overlapping bbox."""
    ar0, ac0, ar1, ac1 = inst_a.bbox
    br0, bc0, br1, bc1 = inst_b.bbox

    ir0 = ar0 if ar0 > br0 else br0
    ic0 = ac0 if ac0 > bc0 else bc0
    ir1 = ar1 if ar1 < br1 else br1
    ic1 = ac1 if ac1 < bc1 else bc1

    if ir0 >= ir1 or ic0 >= ic1:
        return 0.0

    crop_a = inst_a.mask_crop[ir0 - ar0 : ir1 - ar0, ic0 - ac0 : ic1 - ac0]
    crop_b = inst_b.mask_crop[ir0 - br0 : ir1 - br0, ic0 - bc0 : ic1 - bc0]
    inter = int(np.count_nonzero(crop_a & crop_b))
    if inter == 0:
        return 0.0
    union = inst_a.area + inst_b.area - inter
    return float(inter / union)


def _compute_average_precision(
    scores: list[float],
    is_tp: list[bool],
    num_gt: int,
) -> float:
    """Compute exact step-integrated Average Precision (PR-AUC) for one class.

    Detections are sorted by descending confidence and tied confidences are evaluated
    simultaneously so the result is strictly order-invariant:

    .. math::
        \\text{AP} = \\sum_k (R_k - R_{k-1}) \\cdot P_k

    where :math:`R_k = \\text{TP}_k / N_{\\text{gt}}` and
    :math:`P_k = \\text{TP}_k / (\\text{TP}_k + \\text{FP}_k)`. Unmatched ground-truth
    flakes naturally cap the maximum achievable recall below 1.0.

    Returns ``0.0`` when ``num_gt == 0`` or ``len(scores) == 0``.
    """
    if num_gt <= 0 or len(scores) == 0:
        return 0.0

    scores_arr = np.asarray(scores, dtype=np.float64)
    tp_arr = np.asarray(is_tp, dtype=np.int64)

    order = np.argsort(-scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    sorted_tp = tp_arr[order]

    cum_tp = np.cumsum(sorted_tp)
    cum_total = np.arange(1, len(sorted_tp) + 1, dtype=np.int64)

    # Evaluate PR points at the final element of each distinct confidence plateau
    distinct_mask = np.empty(len(sorted_scores), dtype=bool)
    distinct_mask[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    distinct_mask[-1] = True

    tp_at_thresh = cum_tp[distinct_mask]
    total_at_thresh = cum_total[distinct_mask]

    recalls = tp_at_thresh / float(num_gt)
    precisions = tp_at_thresh / total_at_thresh.astype(np.float64)

    prev_recalls = np.empty_like(recalls)
    prev_recalls[0] = 0.0
    prev_recalls[1:] = recalls[:-1]

    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return float(np.clip(ap, 0.0, 1.0))


class SegmentationConfusionMatrix:
    """Streaming O(1)-memory multi-class pixel segmentation confusion matrix.

    Accumulates a ``(num_classes, num_classes)`` integer confusion matrix where rows
    correspond to ground-truth class labels and columns correspond to predicted class
    labels. Designed to stream across thousands of high-resolution (e.g., 1920x1200)
    microscopy frames using constant memory.

    Zero-division & macro-averaging convention:
        - Per-class ``iou``, ``dice``, ``precision``, and ``recall`` safely return
          ``0.0`` whenever their denominator is zero (no ``NaN``s, no warnings).
        - A class is marked ``is_present = (support_px > 0) or (pred_px > 0)``
          (equivalently ``tp + fp + fn > 0``).
        - ``foreground_macro`` averages across present foreground classes in
          ``1..num_classes-1`` (excluding class 0 background), and ``all_class_macro``
          averages across present classes in ``0..num_classes-1``. On full splits where
          all classes appear, this equals the standard unweighted average across all
          classes; on single images or subsets missing a layer, absent classes with
          zero GT and zero predictions do not artificially penalize macro metrics. If
          no classes in a macro group are present, macro metrics safely return ``0.0``.

    Args:
        num_classes: Total number of segmentation classes including background (0).
        class_names: Optional mapping ``{class_id: name}``. Defaults to standard
            graphene layer names for 5 classes (``0: background``, ``1: 1L_monolayer``,
            ..., ``4: 4L_quadlayer``).
    """

    def __init__(
        self,
        num_classes: int = 5,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.num_classes = _validate_positive_int(num_classes, "num_classes", min_value=1)
        self.class_names = _resolve_class_names(self.num_classes, class_names)
        self._cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._num_images = 0

    @property
    def matrix(self) -> np.ndarray:
        """Copy of the accumulated ``(num_classes, num_classes)`` int64 matrix."""
        return self._cm.copy()

    @property
    def num_images(self) -> int:
        """Number of frames accumulated since initialization or last :meth:`reset`."""
        return self._num_images

    def reset(self) -> None:
        """Reset accumulated pixel counts and image counter to zero."""
        self._cm.fill(0)
        self._num_images = 0

    def update(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> None:
        """Accumulate pixel predictions from one 2D mask pair.

        Args:
            pred_mask: Predicted integer label mask of shape ``(H, W)`` with values in
                ``[0, num_classes - 1]``.
            gt_mask: Ground-truth integer label mask of shape ``(H, W)`` with values in
                ``[0, num_classes - 1]``.

        Raises:
            ValueError: If masks are not 2D, have mismatched or empty shapes, have
                non-integer dtypes, or contain labels outside ``[0, num_classes - 1]``.
        """
        pred, gt = _validate_mask_pair(pred_mask, gt_mask, self.num_classes)
        n = self.num_classes
        if n <= 15 and gt.dtype == np.uint8 and pred.dtype == np.uint8:
            flat_idx = gt.ravel() * np.uint8(n) + pred.ravel()
        else:
            flat_idx = gt.ravel().astype(np.int64) * n + pred.ravel().astype(np.int64)
        counts = np.bincount(flat_idx, minlength=n * n)
        self._cm += counts.reshape(n, n)
        self._num_images += 1

    def compute(self) -> dict[str, Any]:
        """Compute JSON-serializable per-class, macro, and overall pixel metrics.

        Returns:
            Dictionary containing ``num_classes``, ``num_images``, ``total_pixels``,
            ``pixel_accuracy``, ``confusion_matrix`` (rows = GT, cols = Pred),
            ``per_class`` (keyed by ``str(class_id)``), ``foreground_macro``, and
            ``all_class_macro``.
        """
        cm = self._cm
        total_pixels = int(cm.sum())
        pixel_accuracy = _safe_div(float(np.trace(cm)), float(total_pixels))

        per_class: dict[str, dict[str, Any]] = {}
        for cid in range(self.num_classes):
            tp = int(cm[cid, cid])
            support_px = int(cm[cid, :].sum())
            pred_px = int(cm[:, cid].sum())
            fn = support_px - tp
            fp = pred_px - tp
            union = tp + fp + fn

            iou = _safe_div(float(tp), float(union))
            dice = _safe_div(float(2 * tp), float(2 * tp + fp + fn))
            precision = _safe_div(float(tp), float(pred_px))
            recall = _safe_div(float(tp), float(support_px))

            per_class[str(cid)] = {
                "class_id": cid,
                "name": self.class_names[cid],
                "support_px": support_px,
                "pred_px": pred_px,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "iou": iou,
                "dice": dice,
                "precision": precision,
                "recall": recall,
                "is_present": union > 0,
            }

        def _macro(cids: range) -> dict[str, Any]:
            present = [per_class[str(c)] for c in cids if per_class[str(c)]["is_present"]]
            n_present = len(present)
            if n_present == 0:
                return {
                    "iou": 0.0,
                    "dice": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "num_present_classes": 0,
                }
            return {
                "iou": float(sum(m["iou"] for m in present) / n_present),
                "dice": float(sum(m["dice"] for m in present) / n_present),
                "precision": float(sum(m["precision"] for m in present) / n_present),
                "recall": float(sum(m["recall"] for m in present) / n_present),
                "num_present_classes": n_present,
            }

        return {
            "num_classes": self.num_classes,
            "num_images": self._num_images,
            "total_pixels": total_pixels,
            "pixel_accuracy": pixel_accuracy,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
            "foreground_macro": _macro(range(1, self.num_classes)),
            "all_class_macro": _macro(range(0, self.num_classes)),
        }


class FlakeDetectionEvaluator:
    """Streaming connected-component flake-level detection evaluator.

    Evaluates whether individual usable graphene flakes (connected components with
    area ``>= min_area_px``) are accurately localized and classified per foreground
    layer ``1..num_classes-1``. Uses fast bounding-box-cropped IoU without allocating
    full ``(H, W)`` boolean masks per component pair, and matches predictions to
    ground-truth flakes of the same class greedily 1-to-1 in descending confidence
    order (tie-breaking equal confidences by highest IoU).

    Only lightweight ``(confidence, is_tp)`` tuples and ground-truth flake counts are
    retained across images, keeping memory negligible across thousands of frames.

    Zero-division & macro-averaging convention:
        - Per-class ``precision``, ``recall``, ``f1``, and ``pr_auc`` safely return
          ``0.0`` when their denominators are zero (e.g., zero GT flakes or zero
          predicted flakes; no ``NaN``s, no warnings).
        - ``foreground_macro`` averages across present foreground classes
          (``gt_flakes > 0 or pred_flakes > 0``); if no foreground class is present,
          all macro metrics safely return ``0.0``.

    Args:
        num_classes: Total number of classes including background (0).
        iou_threshold: Minimum pixel IoU required to count a predicted flake as a true
            positive match with a ground-truth flake of the same class. Must lie in
            ``(0.0, 1.0]``.
        min_area_px: Minimum connected-component area (in pixels) for both GT and
            predicted flakes to be included in evaluation. Must be ``>= 0``.
        class_names: Optional mapping ``{class_id: name}``.
        connectivity: Pixel connectivity for connected-component labeling (``1`` for
            4-connectivity, ``2`` for 8-connectivity). Defaults to ``2``.
    """

    def __init__(
        self,
        num_classes: int = 5,
        iou_threshold: float = 0.50,
        min_area_px: int = 200,
        class_names: dict[int, str] | None = None,
        connectivity: int = 2,
    ) -> None:
        self.num_classes = _validate_positive_int(num_classes, "num_classes", min_value=1)
        self.iou_threshold = _validate_iou_threshold(iou_threshold)
        self.min_area_px = _validate_positive_int(min_area_px, "min_area_px", min_value=0)
        self.class_names = _resolve_class_names(self.num_classes, class_names)
        conn = _validate_positive_int(connectivity, "connectivity", min_value=1)
        if conn not in (1, 2):
            raise ValueError(f"connectivity must be 1 or 2, got {conn}.")
        self.connectivity = conn

        self._gt_counts: dict[int, int] = {c: 0 for c in range(1, self.num_classes)}
        self._scores: dict[int, list[float]] = {c: [] for c in range(1, self.num_classes)}
        self._is_tp: dict[int, list[bool]] = {c: [] for c in range(1, self.num_classes)}
        self._num_images = 0

    @property
    def num_images(self) -> int:
        """Number of frames accumulated since initialization or last :meth:`reset`."""
        return self._num_images

    def reset(self) -> None:
        """Reset all accumulated detection records and ground-truth flake counts."""
        for cid in range(1, self.num_classes):
            self._gt_counts[cid] = 0
            self._scores[cid].clear()
            self._is_tp[cid].clear()
        self._num_images = 0

    def _extract_instances_from_mask(
        self,
        mask: np.ndarray,
        prob_map: np.ndarray | None = None,
    ) -> dict[int, list[_FlakeInstance]]:
        """Extract foreground connected-component flakes ``>= min_area_px`` per class."""
        instances_by_class: dict[int, list[_FlakeInstance]] = {
            c: [] for c in range(1, self.num_classes)
        }
        # Restrict work to the tight foreground bounding box (crucial on 99.86%-bg 1920x1200 frames)
        fg_mask = mask > 0
        fg_rows = np.flatnonzero(fg_mask.any(axis=1))
        if fg_rows.size == 0:
            return instances_by_class

        fg_r0, fg_r1 = int(fg_rows[0]), int(fg_rows[-1]) + 1
        fg_cols = np.flatnonzero(fg_mask[fg_r0:fg_r1].any(axis=0))
        fg_c0, fg_c1 = int(fg_cols[0]), int(fg_cols[-1]) + 1

        fg_crop = mask[fg_r0:fg_r1, fg_c0:fg_c1]
        class_counts = np.bincount(fg_crop.ravel(), minlength=self.num_classes)
        min_required = max(self.min_area_px, 1)

        for cid in range(1, self.num_classes):
            if int(class_counts[cid]) < min_required:
                continue
            class_bin = fg_crop == cid
            c_rows = np.flatnonzero(class_bin.any(axis=1))
            cr0, cr1 = int(c_rows[0]), int(c_rows[-1]) + 1
            c_cols = np.flatnonzero(class_bin[cr0:cr1].any(axis=0))
            cc0, cc1 = int(c_cols[0]), int(c_cols[-1]) + 1

            off_r = fg_r0 + cr0
            off_c = fg_c0 + cc0
            labeled = connected_components(
                class_bin[cr0:cr1, cc0:cc1], connectivity=self.connectivity
            )
            for prop in regionprops(labeled):
                area = int(prop.area)
                if area < min_required:
                    continue
                min_r, min_c, max_r, max_c = (int(v) for v in prop.bbox)
                abs_r0, abs_c0 = min_r + off_r, min_c + off_c
                abs_r1, abs_c1 = max_r + off_r, max_c + off_c
                mask_crop = np.asarray(prop.image, dtype=bool)
                if prob_map is not None:
                    conf = float(
                        prob_map[cid, abs_r0:abs_r1, abs_c0:abs_c1][mask_crop].mean()
                    )
                else:
                    conf = 1.0
                instances_by_class[cid].append(
                    _FlakeInstance(
                        class_id=cid,
                        confidence=conf,
                        bbox=(abs_r0, abs_c0, abs_r1, abs_c1),
                        mask_crop=mask_crop,
                        area=area,
                    )
                )
        return instances_by_class

    def _parse_pred_instances(
        self,
        pred_instances: list[dict[str, Any]],
        spatial_shape: tuple[int, int],
        prob_map: np.ndarray | None = None,
    ) -> dict[int, list[_FlakeInstance]]:
        """Normalize user-supplied predicted flake dicts into ``_FlakeInstance`` objects.

        Each dict in ``pred_instances`` must contain ``"class_id"`` and either:
            - ``"bbox"`` ``(min_row, min_col, max_row, max_col)`` paired with
              ``"mask_crop"`` (or alias ``"binary_mask"``), a 2D boolean mask cropped
              to ``bbox``; OR
            - ``"mask"``, a full-frame 2D boolean/binary mask of shape ``(H, W)``.

        Optional ``"confidence"`` defaults to mean ``prob_map[class_id]`` over the
        instance mask if ``prob_map`` is supplied, otherwise ``1.0``. Background
        entries (``class_id == 0``) and instances smaller than ``min_area_px`` are
        ignored.
        """
        height, width = spatial_shape
        instances_by_class: dict[int, list[_FlakeInstance]] = {
            c: [] for c in range(1, self.num_classes)
        }
        min_required = max(self.min_area_px, 1)

        for idx, raw in enumerate(pred_instances):
            if not isinstance(raw, dict):
                raise ValueError(
                    f"pred_instances[{idx}] must be a dict, got {type(raw).__name__}."
                )
            if "class_id" not in raw:
                raise ValueError(f"pred_instances[{idx}] is missing required key 'class_id'.")

            cid = _validate_positive_int(
                raw["class_id"], f"pred_instances[{idx}]['class_id']", min_value=0
            )
            if cid >= self.num_classes:
                raise ValueError(
                    f"pred_instances[{idx}]['class_id'] must be in [0, {self.num_classes - 1}], "
                    f"got {cid}."
                )
            if cid == 0:
                continue

            if "bbox" in raw and ("mask_crop" in raw or "binary_mask" in raw):
                bbox_raw = raw["bbox"]
                if len(bbox_raw) != 4:
                    raise ValueError(
                        f"pred_instances[{idx}]['bbox'] must have 4 elements "
                        f"(min_row, min_col, max_row, max_col), got {bbox_raw!r}."
                    )
                min_r, min_c, max_r, max_c = (
                    _validate_positive_int(v, f"pred_instances[{idx}]['bbox']", min_value=0)
                    for v in bbox_raw
                )
                if not (0 <= min_r < max_r <= height and 0 <= min_c < max_c <= width):
                    raise ValueError(
                        f"pred_instances[{idx}]['bbox']={bbox_raw!r} is out of bounds "
                        f"for image shape {(height, width)}."
                    )
                crop_key = "mask_crop" if "mask_crop" in raw else "binary_mask"
                mask_crop = np.asarray(raw[crop_key], dtype=bool)
                expected_crop = (max_r - min_r, max_c - min_c)
                if mask_crop.shape != expected_crop:
                    raise ValueError(
                        f"pred_instances[{idx}]['{crop_key}'] shape {mask_crop.shape} "
                        f"does not match bbox shape {expected_crop}."
                    )
            elif "mask" in raw:
                full_mask = np.asarray(raw["mask"], dtype=bool)
                if full_mask.shape != spatial_shape:
                    raise ValueError(
                        f"pred_instances[{idx}]['mask'] shape {full_mask.shape} "
                        f"does not match image shape {spatial_shape}."
                    )
                rows = np.flatnonzero(full_mask.any(axis=1))
                if rows.size == 0:
                    continue
                cols = np.flatnonzero(full_mask.any(axis=0))
                min_r, max_r = int(rows[0]), int(rows[-1]) + 1
                min_c, max_c = int(cols[0]), int(cols[-1]) + 1
                mask_crop = np.ascontiguousarray(full_mask[min_r:max_r, min_c:max_c])
            else:
                raise ValueError(
                    f"pred_instances[{idx}] must provide either ('bbox' and 'mask_crop'/"
                    f"'binary_mask') or 'mask'."
                )

            area = int(np.count_nonzero(mask_crop))
            if area < min_required:
                continue

            if "confidence" in raw and raw["confidence"] is not None:
                raw_conf = raw["confidence"]
                if (
                    isinstance(raw_conf, (bool, np.bool_))
                    or not isinstance(raw_conf, (int, float, np.number))
                    or not np.isfinite(raw_conf)
                ):
                    raise ValueError(
                        f"pred_instances[{idx}]['confidence'] must be a finite number, "
                        f"got {raw_conf!r}."
                    )
                conf = float(raw_conf)
            elif prob_map is not None:
                conf = float(prob_map[cid, min_r:max_r, min_c:max_c][mask_crop].mean())
            else:
                conf = 1.0

            instances_by_class[cid].append(
                _FlakeInstance(
                    class_id=cid,
                    confidence=conf,
                    bbox=(min_r, min_c, max_r, max_c),
                    mask_crop=mask_crop,
                    area=area,
                )
            )
        return instances_by_class

    def _match_class_instances(
        self,
        cid: int,
        preds: list[_FlakeInstance],
        gts: list[_FlakeInstance],
    ) -> None:
        """Greedily match same-class predicted flakes 1-to-1 against GT flakes."""
        num_gt = len(gts)
        self._gt_counts[cid] += num_gt

        if not preds:
            return

        if num_gt == 0:
            for pred in preds:
                self._scores[cid].append(pred.confidence)
                self._is_tp[cid].append(False)
            return

        # Precompute pairwise IoUs only for overlapping bounding boxes
        n_pred = len(preds)
        iou_matrix = np.zeros((n_pred, num_gt), dtype=np.float64)
        for p_idx, p_inst in enumerate(preds):
            for g_idx, g_inst in enumerate(gts):
                iou_matrix[p_idx, g_idx] = _bbox_cropped_iou(p_inst, g_inst)

        # Process predictions in descending confidence order; break equal-confidence
        # ties by highest available IoU (then original index for determinism).
        max_ious = iou_matrix.max(axis=1)
        order = sorted(
            range(n_pred),
            key=lambda i: (-preds[i].confidence, -float(max_ious[i]), i),
        )

        matched_gt = np.zeros(num_gt, dtype=bool)
        for p_idx in order:
            best_gt = -1
            best_iou = -1.0
            row = iou_matrix[p_idx]
            for g_idx in range(num_gt):
                if matched_gt[g_idx]:
                    continue
                iou_val = float(row[g_idx])
                if iou_val >= self.iou_threshold and iou_val > best_iou:
                    best_iou = iou_val
                    best_gt = g_idx

            if best_gt >= 0:
                matched_gt[best_gt] = True
                self._scores[cid].append(preds[p_idx].confidence)
                self._is_tp[cid].append(True)
            else:
                self._scores[cid].append(preds[p_idx].confidence)
                self._is_tp[cid].append(False)

    def update(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        pred_instances: list[dict[str, Any]] | None = None,
        prob_map: np.ndarray | None = None,
    ) -> None:
        """Accumulate flake-level detections for a single microscopy frame.

        Args:
            pred_mask: Predicted integer label mask of shape ``(H, W)`` with values in
                ``[0, num_classes - 1]``.
            gt_mask: Ground-truth integer label mask of shape ``(H, W)`` with values in
                ``[0, num_classes - 1]``.
            pred_instances: Optional explicit list of predicted flake dictionaries
                (ideal for Step 2 Contrast-GMM candidate outputs). Each dict requires
                ``class_id`` and either ``(bbox, mask_crop)`` / ``(bbox, binary_mask)``
                or full-frame ``mask``, plus optional ``confidence``. When ``None``,
                connected components ``>= min_area_px`` are extracted automatically from
                ``pred_mask``.
            prob_map: Optional per-class probability map of shape
                ``(num_classes, H, W)`` (ideal for Step 3 PyTorch U-Net softmax
                outputs). When ``pred_instances`` is ``None``, each extracted component's
                confidence is set to the mean ``prob_map[class_id]`` inside that
                component.

        Raises:
            ValueError: If masks, ``prob_map``, or ``pred_instances`` fail validation.
        """
        pred, gt = _validate_mask_pair(pred_mask, gt_mask, self.num_classes)
        probs = (
            _validate_prob_map(prob_map, self.num_classes, pred.shape)
            if prob_map is not None
            else None
        )

        gt_by_class = self._extract_instances_from_mask(gt, prob_map=None)
        if pred_instances is not None:
            pred_by_class = self._parse_pred_instances(
                pred_instances, spatial_shape=pred.shape, prob_map=probs
            )
        else:
            pred_by_class = self._extract_instances_from_mask(pred, prob_map=probs)

        for cid in range(1, self.num_classes):
            self._match_class_instances(cid, pred_by_class[cid], gt_by_class[cid])

        self._num_images += 1

    def compute(self) -> dict[str, Any]:
        """Compute JSON-serializable per-class and foreground-macro flake metrics.

        Returns:
            Dictionary containing ``num_classes``, ``num_images``, ``iou_threshold``,
            ``min_area_px``, ``per_class`` (keyed by ``str(class_id)`` for foreground
            classes ``1..num_classes-1``), and ``foreground_macro``.
        """
        per_class: dict[str, dict[str, Any]] = {}
        for cid in range(1, self.num_classes):
            gt_flakes = self._gt_counts[cid]
            scores = self._scores[cid]
            tp_flags = self._is_tp[cid]
            pred_flakes = len(scores)
            tp = int(sum(tp_flags))
            fp = pred_flakes - tp
            fn = gt_flakes - tp

            precision = _safe_div(float(tp), float(pred_flakes))
            recall = _safe_div(float(tp), float(gt_flakes))
            f1 = _safe_div(2.0 * precision * recall, precision + recall)
            pr_auc = _compute_average_precision(scores, tp_flags, gt_flakes)

            per_class[str(cid)] = {
                "class_id": cid,
                "name": self.class_names[cid],
                "gt_flakes": gt_flakes,
                "pred_flakes": pred_flakes,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "pr_auc": pr_auc,
                "is_present": (gt_flakes > 0) or (pred_flakes > 0),
            }

        present = [
            per_class[str(c)]
            for c in range(1, self.num_classes)
            if per_class[str(c)]["is_present"]
        ]
        n_present = len(present)
        if n_present == 0:
            fg_macro: dict[str, Any] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "pr_auc": 0.0,
                "num_present_classes": 0,
            }
        else:
            fg_macro = {
                "precision": float(sum(m["precision"] for m in present) / n_present),
                "recall": float(sum(m["recall"] for m in present) / n_present),
                "f1": float(sum(m["f1"] for m in present) / n_present),
                "pr_auc": float(sum(m["pr_auc"] for m in present) / n_present),
                "num_present_classes": n_present,
            }

        return {
            "num_classes": self.num_classes,
            "num_images": self._num_images,
            "iou_threshold": self.iou_threshold,
            "min_area_px": self.min_area_px,
            "per_class": per_class,
            "foreground_macro": fg_macro,
        }


def format_metrics_markdown(
    pixel_metrics: dict[str, Any],
    flake_metrics: dict[str, Any],
    latency_ms: float | None = None,
) -> str:
    """Render pixel-level and flake-level metrics as a GitHub-Flavored Markdown table.

    Args:
        pixel_metrics: Output dictionary from
            :meth:`SegmentationConfusionMatrix.compute`.
        flake_metrics: Output dictionary from
            :meth:`FlakeDetectionEvaluator.compute`.
        latency_ms: Optional mean inference latency in milliseconds per image.

    Returns:
        Multi-line Markdown summary string ready for CLI output, logs, or READMEs.
    """
    px_per_class = pixel_metrics.get("per_class", {})
    fl_per_class = flake_metrics.get("per_class", {})

    def _sort_key(key: str) -> tuple[int, str]:
        try:
            return (0, f"{int(key):06d}")
        except ValueError:
            return (1, str(key))

    all_keys = sorted(set(px_per_class.keys()) | set(fl_per_class.keys()), key=_sort_key)

    lines = [
        "| Class | Support (px) | Px IoU | Px Dice | Px Prec | Px Rec | "
        "GT Flakes | Pred Flakes | Flake Prec | Flake Rec | Flake F1 | PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in all_keys:
        px = px_per_class.get(key)
        fl = fl_per_class.get(key)
        name = (
            px.get("name", key)
            if px is not None
            else (fl.get("name", key) if fl is not None else key)
        )
        if px is not None:
            px_cols = (
                f"{int(px['support_px']):,} | {px['iou']:.4f} | {px['dice']:.4f} | "
                f"{px['precision']:.4f} | {px['recall']:.4f}"
            )
        else:
            px_cols = "- | - | - | - | -"

        if fl is not None:
            fl_cols = (
                f"{int(fl['gt_flakes']):,} | {int(fl['pred_flakes']):,} | "
                f"{fl['precision']:.4f} | {fl['recall']:.4f} | "
                f"{fl['f1']:.4f} | {fl['pr_auc']:.4f}"
            )
        else:
            fl_cols = "- | - | - | - | - | -"

        lines.append(f"| {name} | {px_cols} | {fl_cols} |")

    px_fg = pixel_metrics.get("foreground_macro", {})
    fl_fg = flake_metrics.get("foreground_macro", {})
    lines.append(
        "| **Foreground Macro** | - | "
        f"**{px_fg.get('iou', 0.0):.4f}** | **{px_fg.get('dice', 0.0):.4f}** | "
        f"**{px_fg.get('precision', 0.0):.4f}** | **{px_fg.get('recall', 0.0):.4f}** | "
        "- | - | "
        f"**{fl_fg.get('precision', 0.0):.4f}** | **{fl_fg.get('recall', 0.0):.4f}** | "
        f"**{fl_fg.get('f1', 0.0):.4f}** | **{fl_fg.get('pr_auc', 0.0):.4f}** |"
    )

    px_all = pixel_metrics.get("all_class_macro", {})
    lines.append(
        "| **All-Class Macro** | - | "
        f"{px_all.get('iou', 0.0):.4f} | {px_all.get('dice', 0.0):.4f} | "
        f"{px_all.get('precision', 0.0):.4f} | {px_all.get('recall', 0.0):.4f} | "
        "- | - | - | - | - | - |"
    )

    summary_parts: list[str] = []
    if "pixel_accuracy" in pixel_metrics:
        summary_parts.append(
            f"**Pixel Accuracy:** {pixel_metrics['pixel_accuracy'] * 100.0:.2f}%"
        )
    if "num_images" in pixel_metrics:
        summary_parts.append(f"**Images:** {int(pixel_metrics['num_images']):,}")
    if "iou_threshold" in flake_metrics and "min_area_px" in flake_metrics:
        summary_parts.append(
            f"**Flake Matching:** IoU >= {flake_metrics['iou_threshold']:.2f}, "
            f"area >= {int(flake_metrics['min_area_px'])} px"
        )
    if latency_ms is not None:
        if isinstance(latency_ms, (bool, np.bool_)) or not np.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError(
                f"latency_ms must be a non-negative finite number, got {latency_ms!r}."
            )
        if latency_ms > 0:
            fps = 1000.0 / float(latency_ms)
            summary_parts.append(f"**Latency:** {latency_ms:.2f} ms/img ({fps:.2f} FPS)")
        else:
            summary_parts.append(f"**Latency:** {latency_ms:.2f} ms/img")

    if summary_parts:
        lines.append("")
        lines.append(" | ".join(summary_parts))

    return "\n".join(lines)
