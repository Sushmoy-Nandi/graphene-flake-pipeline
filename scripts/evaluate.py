"""CLI entry point for training, tuning, and evaluating graphene flake detectors.

Supports reproducible, strictly zero-leakage evaluation of the Step 2 physics-based
Contrast-GMM baseline (with clean model-runner dispatch ready for Step 3 PyTorch U-Net):

1. Creates or loads deterministic stratified splits in ``data/metadata/splits.json``
   (340 train-fit / 85 validation stratified by rarest foreground layer present, plus
   all 1,362 official held-out test frames).
2. Fits ``ContrastGMMDetector`` strictly on the 340 train-fit images, sweeps
   ``(mahalanobis_threshold, fp_prob_threshold)`` strictly on the 85 validation images
   (including Stage A-only vs. Stage A+B ablation), and saves the tuned checkpoint to
   ``outputs/checkpoints/contrast_gmm.joblib``.
3. Evaluates on validation and official held-out test splits, exporting strictly valid
   JSON metrics (``data/metadata/baseline_gmm_metrics.json``), printing a crisp
   Markdown benchmark table, and rendering a publication-ready evaluation figure
   (``outputs/figures/04_gmm_baseline_evaluation.png``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

if sys.platform == "win32":
    # Prevent Anaconda MKL + PyTorch duplicate OpenMP runtime aborts on Windows.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Configure headless Matplotlib backend before importing pyplot
import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.measure import find_contours
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from graphene_pipeline.metrics import (  # noqa: E402
    FlakeDetectionEvaluator,
    SegmentationConfusionMatrix,
    format_metrics_markdown,
)
from graphene_pipeline.models.contrast_gmm import (  # noqa: E402
    ContrastGMMConfig,
    ContrastGMMDetector,
)
from graphene_pipeline.preprocessing import compute_optical_contrast  # noqa: E402

# Consistent publication-ready layer palette matching Step 1 EDA figures
LAYER_COLORS: dict[int, str] = {
    1: "#E63946",  # Vivid crimson red (1L Monolayer)
    2: "#F59E0B",  # Warm amber gold (2L Bilayer)
    3: "#10B981",  # Crisp emerald green (3L Trilayer)
    4: "#8B5CF6",  # Electric violet (4L Quadlayer)
}
LAYER_SHORT_LABELS: dict[int, str] = {
    1: "1L (Monolayer)",
    2: "2L (Bilayer)",
    3: "3L (Trilayer)",
    4: "4L (Quadlayer)",
}
CM_CLASS_LABELS: list[str] = ["BG", "1L", "2L", "3L", "4L"]

DEFAULT_MAHAL_GRID: tuple[float, ...] = (2.5, 3.0, 3.5, 4.0, 4.5)
DEFAULT_FP_PROB_GRID: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


# ---------------------------------------------------------------------------
# I/O & Serialization Utilities
# ---------------------------------------------------------------------------


def _configure_stdout() -> None:
    """Safely configure UTF-8 stdout on Windows PowerShell without crashing if piped."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _resolve_repo_path(path_str: str | Path, project_root: Path) -> Path:
    """Resolve a path relative to project_root unless it is already absolute."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def _to_rel_posix(path: Path, project_root: Path) -> str:
    """Convert path to a clean POSIX string relative to project_root when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_rgb_image(path: Path) -> np.ndarray:
    """Load an RGB microscopy image safely using a deterministic context manager."""
    with Image.open(path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _load_semantic_mask(path: Path) -> np.ndarray:
    """Load a 2D uint8 semantic segmentation mask safely using a context manager."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D semantic mask at {path}, got shape {arr.shape}.")
    return arr.astype(np.uint8, copy=False)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Path objects to strict finite JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON export: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    return obj


def _write_json(data: Mapping[str, Any], path: Path) -> None:
    """Write strictly valid JSON (allow_nan=False) with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_jsonable(dict(data))
    with path.open("w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, allow_nan=False)
        f.write("\n")


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(cfg).__name__}.")
    return cfg


# ---------------------------------------------------------------------------
# Deterministic Zero-Leakage Dataset Splits
# ---------------------------------------------------------------------------


def _pair_split_files(images_dir: Path, masks_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pair sorted *.jpg microscopy images with *.png semantic masks by UUID stem."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    img_map = {p.stem: p for p in sorted(images_dir.glob("*.jpg"))}
    msk_map = {p.stem: p for p in sorted(masks_dir.glob("*.png"))}

    if not img_map:
        raise FileNotFoundError(f"No .jpg images found in {images_dir}")
    if set(img_map.keys()) != set(msk_map.keys()):
        only_img = sorted(set(img_map) - set(msk_map))
        only_msk = sorted(set(msk_map) - set(img_map))
        raise ValueError(
            f"Image/mask stem mismatch between {images_dir} and {masks_dir}: "
            f"{len(only_img)} unmatched images, {len(only_msk)} unmatched masks."
        )

    return [(stem, img_map[stem], msk_map[stem]) for stem in sorted(img_map.keys())]


def _rarest_layer_stratum(unique_classes: set[int]) -> str:
    """Assign stratification label by rarest foreground layer present (4 > 3 > 2 > 1 > 0_empty)."""
    for cls_id in (4, 3, 2, 1):
        if cls_id in unique_classes:
            return f"{cls_id}L"
    return "0_empty"


def _compute_split_presence(
    records: Sequence[Mapping[str, Any]],
    unique_by_id: Mapping[str, set[int]],
) -> dict[str, int]:
    """Count images containing each foreground layer (1L..4L) plus background-only frames."""
    counts = {
        "1L_monolayer": 0,
        "2L_bilayer": 0,
        "3L_trilayer": 0,
        "4L_quadlayer": 0,
        "0_empty": 0,
    }
    key_map = {
        1: "1L_monolayer",
        2: "2L_bilayer",
        3: "3L_trilayer",
        4: "4L_quadlayer",
    }
    for rec in records:
        uniq = unique_by_id[str(rec["id"])]
        has_fg = False
        for cid, cname in key_map.items():
            if cid in uniq:
                counts[cname] += 1
                has_fg = True
        if not has_fg:
            counts["0_empty"] += 1
    return counts


def _validate_splits_disjoint(splits_data: Mapping[str, Any], project_root: Path) -> None:
    """Verify train_fit, val, and test splits are strictly disjoint and files exist."""
    splits_dict = splits_data.get("splits")
    if not isinstance(splits_dict, Mapping):
        raise ValueError("Invalid splits.json: missing 'splits' mapping.")
    for split_name in ("train_fit", "val", "test"):
        if split_name not in splits_dict or not isinstance(splits_dict[split_name], list):
            raise ValueError(f"Invalid splits.json: missing list for split '{split_name}'.")
        ids_list = [str(r["id"]) for r in splits_dict[split_name]]
        if len(ids_list) != len(set(ids_list)):
            raise ValueError(
                f"Duplicate sample IDs detected within split '{split_name}': "
                f"{len(ids_list)} entries vs {len(set(ids_list))} unique IDs."
            )

    train_ids = {str(r["id"]) for r in splits_dict["train_fit"]}
    val_ids = {str(r["id"]) for r in splits_dict["val"]}
    test_ids = {str(r["id"]) for r in splits_dict["test"]}

    if train_ids & val_ids:
        raise ValueError(f"Data leakage detected: {len(train_ids & val_ids)} IDs in both train_fit and val.")
    if train_ids & test_ids:
        raise ValueError(f"Data leakage detected: {len(train_ids & test_ids)} IDs in both train_fit and test.")
    if val_ids & test_ids:
        raise ValueError(f"Data leakage detected: {len(val_ids & test_ids)} IDs in both val and test.")

    # Spot-check first and last file paths per split exist
    for split_name in ("train_fit", "val", "test"):
        recs = splits_dict[split_name]
        if not recs:
            raise ValueError(f"Split '{split_name}' is empty in splits.json.")
        for sample in (recs[0], recs[-1]):
            img_p = _resolve_repo_path(sample["image"], project_root)
            msk_p = _resolve_repo_path(sample["mask"], project_root)
            if not img_p.exists() or not msk_p.exists():
                raise FileNotFoundError(
                    f"Missing dataset file referenced by splits.json ({split_name}): "
                    f"image={img_p}, mask={msk_p}"
                )


def load_or_create_splits(
    cfg: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Load deterministic splits.json if present, else generate and persist it."""
    metadata_dir = _resolve_repo_path(cfg["data"]["metadata_dir"], project_root)
    splits_path = metadata_dir / "splits.json"

    if splits_path.exists():
        with splits_path.open("r", encoding="utf-8") as f:
            splits_data = json.load(f)
        _validate_splits_disjoint(splits_data, project_root)
        counts = splits_data.get("counts", {})
        print(
            f"[Splits] Loaded existing deterministic splits from {_to_rel_posix(splits_path, project_root)} "
            f"(train_fit={counts.get('train_fit')}, val={counts.get('val')}, test={counts.get('test')})"
        )
        return splits_data

    raw_graphene_dir = _resolve_repo_path(cfg["data"]["raw_dir"], project_root) / "graphene"
    train_pairs = _pair_split_files(
        raw_graphene_dir / "train_images",
        raw_graphene_dir / "train_semantic_masks",
    )
    test_pairs = _pair_split_files(
        raw_graphene_dir / "test_images",
        raw_graphene_dir / "test_semantic_masks",
    )

    seed = int(cfg.get("seed", 42))
    val_fraction = float(cfg.get("contrast_gmm", {}).get("val_fraction", 0.20))

    print(
        f"[Splits] Scanning {len(train_pairs)} train and {len(test_pairs)} test masks "
        f"for deterministic stratified splitting (seed={seed}, val_fraction={val_fraction:.2f})..."
    )

    unique_by_id: dict[str, set[int]] = {}
    train_strata: list[str] = []
    for stem, _, msk_path in tqdm(
        train_pairs,
        desc="Scan train masks",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        mask = _load_semantic_mask(msk_path)
        uniq = {int(v) for v in np.unique(mask).tolist()}
        unique_by_id[stem] = uniq
        train_strata.append(_rarest_layer_stratum(uniq))

    for stem, _, msk_path in tqdm(
        test_pairs,
        desc="Scan test masks ",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        mask = _load_semantic_mask(msk_path)
        unique_by_id[stem] = {int(v) for v in np.unique(mask).tolist()}

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_fraction,
        random_state=seed,
    )
    indices = np.arange(len(train_pairs))
    train_idx, val_idx = next(splitter.split(indices, train_strata))

    def _build_records(
        pair_list: Sequence[tuple[str, Path, Path]],
        idx_list: Sequence[int] | None = None,
        strata_list: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        selected = (
            [(pair_list[int(i)], strata_list[int(i)] if strata_list is not None else None) for i in idx_list]
            if idx_list is not None
            else [(p, None) for p in pair_list]
        )
        records: list[dict[str, Any]] = []
        for (stem, img_p, msk_p), stratum in selected:
            rec: dict[str, Any] = {
                "id": stem,
                "image": _to_rel_posix(img_p, project_root),
                "mask": _to_rel_posix(msk_p, project_root),
            }
            if stratum is not None:
                rec["stratum"] = stratum
            records.append(rec)
        records.sort(key=lambda r: str(r["id"]))
        return records

    train_fit_records = _build_records(train_pairs, train_idx, train_strata)
    val_records = _build_records(train_pairs, val_idx, train_strata)
    test_records = _build_records(test_pairs)

    def _stratum_counts(recs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for rec in recs:
            s = str(rec["stratum"])
            out[s] = out.get(s, 0) + 1
        return {k: out[k] for k in sorted(out.keys())}

    splits_data: dict[str, Any] = {
        "seed": seed,
        "val_fraction": val_fraction,
        "stratification_rule": "rarest_foreground_layer_present (4L > 3L > 2L > 1L > 0_empty)",
        "counts": {
            "train_fit": len(train_fit_records),
            "val": len(val_records),
            "train_total": len(train_pairs),
            "test": len(test_records),
        },
        "stratum_counts": {
            "train_fit": _stratum_counts(train_fit_records),
            "val": _stratum_counts(val_records),
        },
        "per_class_image_presence": {
            "train_fit": _compute_split_presence(train_fit_records, unique_by_id),
            "val": _compute_split_presence(val_records, unique_by_id),
            "test": _compute_split_presence(test_records, unique_by_id),
        },
        "splits": {
            "train_fit": train_fit_records,
            "val": val_records,
            "test": test_records,
        },
    }

    _validate_splits_disjoint(splits_data, project_root)
    _write_json(splits_data, splits_path)
    print(
        f"[Splits] Created & saved {_to_rel_posix(splits_path, project_root)} "
        f"(train_fit={len(train_fit_records)}, val={len(val_records)}, test={len(test_records)})"
    )
    return splits_data


# ---------------------------------------------------------------------------
# Contrast-GMM Validation Sweep & Stage A vs. Stage A+B Ablation
# ---------------------------------------------------------------------------


def _summarize_latency(latencies_ms: Sequence[float], wall_s: float) -> dict[str, float]:
    """Compute mean, median, p95, min, max inference latency statistics in ms/image."""
    if not latencies_ms:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
            "fps_mean": 0.0,
            "total_eval_wall_s": float(wall_s),
        }
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean": mean_ms,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95.0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "fps_mean": float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
        "total_eval_wall_s": float(wall_s),
    }


def _pack_ablation_point(
    pixel_metrics: Mapping[str, Any],
    flake_metrics: Mapping[str, Any],
    *,
    method: str,
    fp_prob_threshold: float | None,
) -> dict[str, Any]:
    """Extract a compact summary of pixel and flake metrics for ablation comparison."""
    fl_per_cls = flake_metrics["per_class"]
    total_gt_flakes = sum(int(v["gt_flakes"]) for v in fl_per_cls.values())
    total_pred_flakes = sum(int(v["pred_flakes"]) for v in fl_per_cls.values())
    total_tp_flakes = sum(int(v["tp"]) for v in fl_per_cls.values())
    return {
        "method": method,
        "fp_prob_threshold": float(fp_prob_threshold) if fp_prob_threshold is not None else None,
        "pixel_foreground_macro": dict(pixel_metrics["foreground_macro"]),
        "flake_foreground_macro": dict(flake_metrics["foreground_macro"]),
        "total_gt_flakes": int(total_gt_flakes),
        "total_pred_flakes": int(total_pred_flakes),
        "total_tp_flakes": int(total_tp_flakes),
        "per_class_flake_f1": {k: float(v["f1"]) for k, v in fl_per_cls.items()},
        "per_class_flake_precision": {k: float(v["precision"]) for k, v in fl_per_cls.items()},
        "per_class_flake_recall": {k: float(v["recall"]) for k, v in fl_per_cls.items()},
        "per_class_flake_pr_auc": {k: float(v["pr_auc"]) for k, v in fl_per_cls.items()},
    }


def _predict_true_stage_a_only(
    detector: ContrastGMMDetector,
    image_rgb: np.ndarray,
    *,
    mahalanobis_threshold: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run strictly Stage A pixel Contrast-GMM proposals with zero Stage B classifier usage.

    Uses each connected component's raw Stage A pixel-assigned class (``cand.stage_a_class``)
    and a parameter-free Mahalanobis confidence score ``1 / (1 + d_M)`` derived purely from
    Stage A's fitted class GMM distance (features index ``7 + (cls_id - 1)``).
    """
    img_f32 = np.asarray(image_rgb, dtype=np.float32)
    contrast = compute_optical_contrast(
        img_f32,
        apply_flat_field=detector.config.apply_flat_field,
        sigma=detector.config.flat_field_sigma,
    )
    candidates = detector._propose_candidates(
        contrast,
        mahalanobis_threshold=float(mahalanobis_threshold),
    )

    h, w = contrast.shape[:2]
    pred_mask = np.zeros((h, w), dtype=np.uint8)
    instances: list[dict[str, Any]] = []

    fg_mahal_offset = 7  # mahal_class_1..K-1 in ContrastGMMDetector feature vector
    for cand in candidates:
        cls_id = int(cand.stage_a_class)
        d_mahal = float(cand.features[fg_mahal_offset + (cls_id - 1)])
        conf = float(1.0 / (1.0 + max(d_mahal, 0.0)))
        instances.append(
            {
                "class_id": cls_id,
                "confidence": conf,
                "area_px": int(cand.area_px),
                "bbox": cand.bbox,
                "mask_crop": cand.mask_crop,
            }
        )

    # Paint ascending by (confidence, area_px) so higher Stage A confidence wins overlaps
    for inst in sorted(instances, key=lambda d: (d["confidence"], d["area_px"])):
        r0, c0, r1, c1 = inst["bbox"]
        pred_mask[r0:r1, c0:c1][inst["mask_crop"]] = np.uint8(inst["class_id"])

    instances.sort(key=lambda d: (d["confidence"], d["area_px"]), reverse=True)
    return pred_mask, instances


def evaluate_true_stage_a_only(
    detector: ContrastGMMDetector,
    records: Sequence[Mapping[str, Any]],
    project_root: Path,
    *,
    mahalanobis_threshold: float,
    num_classes: int,
    class_names: dict[int, str],
    min_area_px: int,
    iou_threshold: float = 0.50,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate strictly Stage A (pixel Contrast-GMM only, no Stage B classifier) on a split."""
    px_eval = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_eval = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )
    for rec in tqdm(
        records,
        desc=f"True Stage A tau={mahalanobis_threshold:.1f}",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        img_rgb = _load_rgb_image(_resolve_repo_path(rec["image"], project_root))
        gt_mask = _load_semantic_mask(_resolve_repo_path(rec["mask"], project_root))
        pred_mask, pred_instances = _predict_true_stage_a_only(
            detector,
            img_rgb,
            mahalanobis_threshold=mahalanobis_threshold,
        )
        px_eval.update(pred_mask, gt_mask)
        fl_eval.update(pred_mask, gt_mask, pred_instances=pred_instances)

    return px_eval.compute(), fl_eval.compute()


def _build_stage_ablation_dict(
    tau: float,
    stage_a_pixel: Mapping[str, Any],
    stage_a_flake: Mapping[str, Any],
    stage_ab_pixel: Mapping[str, Any],
    stage_ab_flake: Mapping[str, Any],
    p_star: float,
    *,
    stage_b_ungated_pixel: Mapping[str, Any] | None = None,
    stage_b_ungated_flake: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build true Stage A-only vs. Stage A+B ablation summary (plus optional ungated Stage B)."""
    a_pack = _pack_ablation_point(
        stage_a_pixel,
        stage_a_flake,
        method="true_stage_a_gmm_only_no_classifier",
        fp_prob_threshold=None,
    )
    ab_pack = _pack_ablation_point(
        stage_ab_pixel,
        stage_ab_flake,
        method="stage_a_plus_stage_b_tuned",
        fp_prob_threshold=p_star,
    )

    a_pred = a_pack["total_pred_flakes"]
    ab_pred = ab_pack["total_pred_flakes"]
    reduction_pct = (
        100.0 * (a_pred - ab_pred) / float(a_pred) if a_pred > 0 else 0.0
    )

    a_fl = a_pack["flake_foreground_macro"]
    ab_fl = ab_pack["flake_foreground_macro"]
    a_px = a_pack["pixel_foreground_macro"]
    ab_px = ab_pack["pixel_foreground_macro"]

    out: dict[str, Any] = {
        "mahalanobis_threshold": float(tau),
        "stage_a_only": a_pack,
        "stage_a_plus_b": ab_pack,
        "delta_stage_ab_minus_a": {
            "flake_precision": float(ab_fl["precision"] - a_fl["precision"]),
            "flake_recall": float(ab_fl["recall"] - a_fl["recall"]),
            "flake_f1": float(ab_fl["f1"] - a_fl["f1"]),
            "flake_pr_auc": float(ab_fl["pr_auc"] - a_fl["pr_auc"]),
            "pixel_iou": float(ab_px["iou"] - a_px["iou"]),
            "pixel_dice": float(ab_px["dice"] - a_px["dice"]),
            "pixel_precision": float(ab_px["precision"] - a_px["precision"]),
            "pixel_recall": float(ab_px["recall"] - a_px["recall"]),
            "pred_flakes_reduction_pct": float(reduction_pct),
        },
    }
    if stage_b_ungated_pixel is not None and stage_b_ungated_flake is not None:
        out["stage_b_ungated_p_fg_0.00"] = _pack_ablation_point(
            stage_b_ungated_pixel,
            stage_b_ungated_flake,
            method="stage_b_reclassified_ungated_p_fg_0.00",
            fp_prob_threshold=0.0,
        )
    return out


def sweep_contrast_gmm_thresholds(
    detector: ContrastGMMDetector,
    val_records: Sequence[Mapping[str, Any]],
    project_root: Path,
    *,
    num_classes: int,
    class_names: dict[int, str],
    min_area_px: int,
    iou_threshold: float = 0.50,
    mahal_grid: Sequence[float] = DEFAULT_MAHAL_GRID,
    fp_prob_grid: Sequence[float] = DEFAULT_FP_PROB_GRID,
) -> tuple[float, float, dict[str, Any]]:
    """Sweep (mahalanobis_threshold, fp_prob_threshold) strictly on the validation split.

    Streams one image at a time (constant low RAM), running Stage A once per
    ``mahalanobis_threshold`` and re-filtering proposals across all ``fp_prob_threshold``
    values (plus ``0.0`` for the Stage A-only ablation) in <1 ms per threshold.
    """
    all_p_values = [0.0, *[float(p) for p in fp_prob_grid]]
    sweep_rows: list[dict[str, Any]] = []
    stage_a_by_tau: dict[float, tuple[dict[str, Any], dict[str, Any]]] = {}
    tuned_metrics_by_pair: dict[tuple[float, float], tuple[dict[str, Any], dict[str, Any]]] = {}

    print(
        f"[Val Sweep] Sweeping {len(mahal_grid)} mahalanobis_threshold x "
        f"{len(fp_prob_grid)} fp_prob_threshold = {len(mahal_grid) * len(fp_prob_grid)} combos "
        f"on {len(val_records)} validation images (strictly zero test leakage)..."
    )

    for tau in mahal_grid:
        tau_f = float(tau)
        px_evals = {
            p: SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
            for p in all_p_values
        }
        fl_evals = {
            p: FlakeDetectionEvaluator(
                num_classes=num_classes,
                iou_threshold=iou_threshold,
                min_area_px=min_area_px,
                class_names=class_names,
            )
            for p in all_p_values
        }

        for rec in tqdm(
            val_records,
            desc=f"Val sweep tau={tau_f:.1f}",
            unit="img",
            ascii=True,
            ncols=100,
        ):
            img_rgb = _load_rgb_image(_resolve_repo_path(rec["image"], project_root))
            gt_mask = _load_semantic_mask(_resolve_repo_path(rec["mask"], project_root))

            scored = detector.score_proposals(img_rgb, mahalanobis_threshold=tau_f)
            for p in all_p_values:
                res = detector.filter_scored_proposals(scored, fp_prob_threshold=p)
                px_evals[p].update(res["pred_mask"], gt_mask)
                fl_evals[p].update(
                    res["pred_mask"],
                    gt_mask,
                    pred_instances=res["pred_instances"],
                )

        stage_a_by_tau[tau_f] = (px_evals[0.0].compute(), fl_evals[0.0].compute())

        for p in fp_prob_grid:
            p_f = float(p)
            px_m = px_evals[p_f].compute()
            fl_m = fl_evals[p_f].compute()
            tuned_metrics_by_pair[(tau_f, p_f)] = (px_m, fl_m)

            px_fg = px_m["foreground_macro"]
            fl_fg = fl_m["foreground_macro"]
            total_pred_flakes = sum(
                int(v["pred_flakes"]) for v in fl_m["per_class"].values()
            )
            sweep_rows.append(
                {
                    "mahalanobis_threshold": tau_f,
                    "fp_prob_threshold": p_f,
                    "fg_macro_flake_f1": float(fl_fg["f1"]),
                    "fg_macro_flake_precision": float(fl_fg["precision"]),
                    "fg_macro_flake_recall": float(fl_fg["recall"]),
                    "fg_macro_flake_pr_auc": float(fl_fg["pr_auc"]),
                    "fg_macro_pixel_dice": float(px_fg["dice"]),
                    "fg_macro_pixel_iou": float(px_fg["iou"]),
                    "fg_macro_pixel_precision": float(px_fg["precision"]),
                    "fg_macro_pixel_recall": float(px_fg["recall"]),
                    "total_pred_flakes": int(total_pred_flakes),
                }
            )

    # Sort strictly by Val FG Macro Flake F1 (tie-break: Val FG Macro Pixel Dice)
    sweep_rows.sort(
        key=lambda r: (
            r["fg_macro_flake_f1"],
            r["fg_macro_pixel_dice"],
            r["fg_macro_flake_pr_auc"],
        ),
        reverse=True,
    )

    best = sweep_rows[0]
    best_tau = float(best["mahalanobis_threshold"])
    best_p = float(best["fp_prob_threshold"])

    # Evaluate true Stage A-only (raw stage_a_class + Mahalanobis confidence, zero Stage B classifier)
    true_stage_a_px, true_stage_a_fl = evaluate_true_stage_a_only(
        detector,
        val_records,
        project_root,
        mahalanobis_threshold=best_tau,
        num_classes=num_classes,
        class_names=class_names,
        min_area_px=min_area_px,
        iou_threshold=iou_threshold,
    )
    ungated_b_px, ungated_b_fl = stage_a_by_tau[best_tau]
    best_px, best_fl = tuned_metrics_by_pair[(best_tau, best_p)]
    ablation = _build_stage_ablation_dict(
        tau=best_tau,
        stage_a_pixel=true_stage_a_px,
        stage_a_flake=true_stage_a_fl,
        stage_ab_pixel=best_px,
        stage_ab_flake=best_fl,
        p_star=best_p,
        stage_b_ungated_pixel=ungated_b_px,
        stage_b_ungated_flake=ungated_b_fl,
    )

    print("\n[Val Sweep] Top 5 (mahalanobis_threshold, fp_prob_threshold) configurations on Val:")
    print(
        "  Rank |  tau | p_fg | Flake F1 | Flake Prec | Flake Rec | PR-AUC | Px Dice | Px IoU | Pred Flakes"
    )
    print(
        "  -----+------+------+----------+------------+-----------+--------+---------+--------+------------"
    )
    for rank, row in enumerate(sweep_rows[:5], start=1):
        print(
            f"  {rank:>4d} | {row['mahalanobis_threshold']:>4.1f} | {row['fp_prob_threshold']:>4.2f} | "
            f"{row['fg_macro_flake_f1']:>8.4f} | {row['fg_macro_flake_precision']:>10.4f} | "
            f"{row['fg_macro_flake_recall']:>9.4f} | {row['fg_macro_flake_pr_auc']:>6.4f} | "
            f"{row['fg_macro_pixel_dice']:>7.4f} | {row['fg_macro_pixel_iou']:>6.4f} | "
            f"{row['total_pred_flakes']:>11,d}"
        )

    a_fl = ablation["stage_a_only"]["flake_foreground_macro"]
    ab_fl = ablation["stage_a_plus_b"]["flake_foreground_macro"]
    d_ab = ablation["delta_stage_ab_minus_a"]
    print(
        f"\n[Val Ablation @ tau={best_tau:.1f}] True Stage A only (no classifier) vs. Stage A+B (p_fg>={best_p:.2f}):\n"
        f"  Flake Prec : {a_fl['precision']:.4f} -> {ab_fl['precision']:.4f} ({d_ab['flake_precision']:+.4f})\n"
        f"  Flake Rec  : {a_fl['recall']:.4f} -> {ab_fl['recall']:.4f} ({d_ab['flake_recall']:+.4f})\n"
        f"  Flake F1   : {a_fl['f1']:.4f} -> {ab_fl['f1']:.4f} ({d_ab['flake_f1']:+.4f})\n"
        f"  PR-AUC     : {a_fl['pr_auc']:.4f} -> {ab_fl['pr_auc']:.4f} ({d_ab['flake_pr_auc']:+.4f})\n"
        f"  Pred Flakes: {ablation['stage_a_only']['total_pred_flakes']:,d} -> "
        f"{ablation['stage_a_plus_b']['total_pred_flakes']:,d} "
        f"({d_ab['pred_flakes_reduction_pct']:+.1f}% reduction)"
    )

    sweep_summary = {
        "grid": {
            "mahalanobis_threshold": [float(t) for t in mahal_grid],
            "fp_prob_threshold": [float(p) for p in fp_prob_grid],
        },
        "num_combinations_evaluated": len(sweep_rows),
        "selection_criterion": "max val foreground_macro flake F1 (tie-break: val foreground_macro pixel Dice)",
        "top_5": sweep_rows[:5],
        "all_results": sweep_rows,
        "stage_a_vs_stage_ab_ablation_val": ablation,
    }
    return best_tau, best_p, sweep_summary


def compute_val_stage_ablation_only(
    detector: ContrastGMMDetector,
    val_records: Sequence[Mapping[str, Any]],
    project_root: Path,
    *,
    num_classes: int,
    class_names: dict[int, str],
    min_area_px: int,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute true Stage A-only vs. Stage A+B ablation on val for a loaded checkpoint (--skip-fit)."""
    tau = float(detector.config.mahalanobis_threshold)
    p_star = float(detector.config.fp_prob_threshold)
    px_true_a = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_true_a = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )
    px_ungated_b = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_ungated_b = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )
    px_ab = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_ab = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )

    for rec in tqdm(
        val_records,
        desc="Val Stage A/B ablation",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        img_rgb = _load_rgb_image(_resolve_repo_path(rec["image"], project_root))
        gt_mask = _load_semantic_mask(_resolve_repo_path(rec["mask"], project_root))

        # True Stage A only (raw stage_a_class + Mahalanobis confidence, zero Stage B classifier)
        pred_a_mask, pred_a_inst = _predict_true_stage_a_only(
            detector,
            img_rgb,
            mahalanobis_threshold=tau,
        )
        px_true_a.update(pred_a_mask, gt_mask)
        fl_true_a.update(pred_a_mask, gt_mask, pred_instances=pred_a_inst)

        # Stage B ungated (p_fg >= 0.0) & Stage A+B tuned (p_fg >= p_star)
        scored = detector.score_proposals(img_rgb, mahalanobis_threshold=tau)
        res_ungated = detector.filter_scored_proposals(scored, fp_prob_threshold=0.0)
        px_ungated_b.update(res_ungated["pred_mask"], gt_mask)
        fl_ungated_b.update(
            res_ungated["pred_mask"],
            gt_mask,
            pred_instances=res_ungated["pred_instances"],
        )

        res_ab = detector.filter_scored_proposals(scored, fp_prob_threshold=p_star)
        px_ab.update(res_ab["pred_mask"], gt_mask)
        fl_ab.update(res_ab["pred_mask"], gt_mask, pred_instances=res_ab["pred_instances"])

    return _build_stage_ablation_dict(
        tau=tau,
        stage_a_pixel=px_true_a.compute(),
        stage_a_flake=fl_true_a.compute(),
        stage_ab_pixel=px_ab.compute(),
        stage_ab_flake=fl_ab.compute(),
        p_star=p_star,
        stage_b_ungated_pixel=px_ungated_b.compute(),
        stage_b_ungated_flake=fl_ungated_b.compute(),
    )


# ---------------------------------------------------------------------------
# Streaming Split Evaluation & Lightweight Per-Image Summaries
# ---------------------------------------------------------------------------


def _summarize_single_frame(
    rec: Mapping[str, Any],
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    res: Mapping[str, Any],
    *,
    num_classes: int,
    min_area_px: int,
) -> dict[str, Any]:
    """Compute a tiny per-image summary dict for qualitative example selection."""
    if num_classes <= 15 and gt_mask.dtype == np.uint8 and pred_mask.dtype == np.uint8:
        flat_cm = gt_mask.ravel() * np.uint8(num_classes) + pred_mask.ravel()
    else:
        flat_cm = (
            gt_mask.ravel().astype(np.int64) * num_classes
            + pred_mask.ravel().astype(np.int64)
        )
    cm_img = np.bincount(flat_cm, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    gt_px = cm_img.sum(axis=1)
    pred_px = cm_img.sum(axis=0)
    tp_px = np.diag(cm_img)

    gt_fg_px = int(gt_px[1:].sum())
    pred_fg_px = int(pred_px[1:].sum())
    fg_tp = int(tp_px[1:].sum())
    fg_dice_exact = (
        float(2.0 * fg_tp / (gt_fg_px + pred_fg_px))
        if (gt_fg_px + pred_fg_px) > 0
        else 0.0
    )

    per_class_dice: dict[int, float] = {}
    gt_layers: list[int] = []
    for c in range(1, num_classes):
        sup = int(gt_px[c])
        prd = int(pred_px[c])
        tp = int(tp_px[c])
        per_class_dice[c] = float(2.0 * tp / (sup + prd)) if (sup + prd) > 0 else 0.0
        if sup >= min_area_px:
            gt_layers.append(c)

    fg_macro_dice_gt = (
        float(np.mean([per_class_dice[c] for c in gt_layers]))
        if gt_layers
        else 0.0
    )

    adjacent_confusion_px = 0
    for r in range(1, num_classes):
        for c in range(1, num_classes):
            if abs(r - c) == 1:
                adjacent_confusion_px += int(cm_img[r, c])

    gt_bbox: tuple[int, int, int, int] | None = None
    gt_bbox_max_dim = 0
    if gt_fg_px > 0:
        fg_bin = gt_mask > 0
        rows = np.flatnonzero(fg_bin.any(axis=1))
        if rows.size > 0:
            r0, r1 = int(rows[0]), int(rows[-1]) + 1
            cols = np.flatnonzero(fg_bin[r0:r1].any(axis=0))
            c0, c1 = int(cols[0]), int(cols[-1]) + 1
            gt_bbox = (r0, c0, r1, c1)
            gt_bbox_max_dim = max(r1 - r0, c1 - c0)

    return {
        "id": str(rec["id"]),
        "image": str(rec["image"]),
        "mask": str(rec["mask"]),
        "bg_rgb": [float(v) for v in res["bg_rgb"]],
        "bg_valid": bool(res["bg_valid"]),
        "gt_layers": gt_layers,
        "gt_fg_px": gt_fg_px,
        "pred_fg_px": pred_fg_px,
        "fg_tp_px": fg_tp,
        "fg_dice_exact": fg_dice_exact,
        "fg_macro_dice_gt": fg_macro_dice_gt,
        "per_class_dice": {str(k): float(v) for k, v in per_class_dice.items()},
        "adjacent_confusion_px": int(adjacent_confusion_px),
        "num_pred_instances": len(res["pred_instances"]),
        "all_candidates": int(res["all_candidates"]),
        "gt_bbox": list(gt_bbox) if gt_bbox is not None else None,
        "gt_bbox_max_dim": int(gt_bbox_max_dim),
    }


def evaluate_contrast_gmm_split(
    detector: ContrastGMMDetector,
    records: Sequence[Mapping[str, Any]],
    project_root: Path,
    *,
    split_label: str,
    num_classes: int,
    class_names: dict[int, str],
    min_area_px: int,
    iou_threshold: float = 0.50,
    collect_frame_summaries: bool = False,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, float],
    dict[str, Any],
    list[dict[str, Any]],
]:
    """Evaluate ContrastGMMDetector on a full split using streaming O(1)-memory accumulators."""
    px_eval = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_eval = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )

    latencies_ms: list[float] = []
    invalid_bg_frames = 0
    total_candidates = 0
    total_accepted = 0
    frame_summaries: list[dict[str, Any]] = []

    t_wall0 = time.perf_counter()
    for rec in tqdm(
        records,
        desc=f"Eval {split_label:<10s}",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        img_rgb = _load_rgb_image(_resolve_repo_path(rec["image"], project_root))
        gt_mask = _load_semantic_mask(_resolve_repo_path(rec["mask"], project_root))

        res = detector.predict(img_rgb)
        pred_mask = res["pred_mask"]
        pred_instances = res["pred_instances"]

        px_eval.update(pred_mask, gt_mask)
        fl_eval.update(pred_mask, gt_mask, pred_instances=pred_instances)

        latencies_ms.append(float(res["latency_ms"]))
        if not res["bg_valid"]:
            invalid_bg_frames += 1
        total_candidates += int(res["all_candidates"])
        total_accepted += len(pred_instances)

        if collect_frame_summaries:
            frame_summaries.append(
                _summarize_single_frame(
                    rec,
                    gt_mask,
                    pred_mask,
                    res,
                    num_classes=num_classes,
                    min_area_px=min_area_px,
                )
            )

    wall_s = time.perf_counter() - t_wall0
    pixel_metrics = px_eval.compute()
    flake_metrics = fl_eval.compute()
    latency_stats = _summarize_latency(latencies_ms, wall_s)
    n_imgs = max(len(records), 1)
    diagnostics = {
        "invalid_bg_frames": int(invalid_bg_frames),
        "total_stage_a_candidates": int(total_candidates),
        "total_stage_b_accepted": int(total_accepted),
        "mean_candidates_per_image": float(total_candidates / n_imgs),
        "mean_accepted_per_image": float(total_accepted / n_imgs),
    }
    return pixel_metrics, flake_metrics, latency_stats, diagnostics, frame_summaries


# ---------------------------------------------------------------------------
# Qualitative Example Selection & Publication-Ready Figure (Figure 4)
# ---------------------------------------------------------------------------


def _is_blue_teal_substrate(bg_rgb: Sequence[float]) -> bool:
    """Detect Blue-Teal SiO2 batch (G - R >= 15) vs. Violet-Purple SiO2 (R >= G)."""
    return len(bg_rgb) >= 2 and (float(bg_rgb[1]) - float(bg_rgb[0])) >= 15.0


def _substrate_regime_label(bg_rgb: Sequence[float]) -> str:
    """Classify substrate visual batch matching Step 1 EDA (Blue-Teal vs. Violet-Purple SiO2)."""
    if len(bg_rgb) >= 3 and float(bg_rgb[2]) < 70.0:
        return "Dark / Tape-Contaminated"
    return "Blue-Teal SiO\u2082" if _is_blue_teal_substrate(bg_rgb) else "Violet-Purple SiO\u2082"


def select_qualitative_examples(
    frame_summaries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically select 3 diverse test examples for Panel C.

    1. Multi-layer success case (ideally 3L-4L terraced crystal accurately separated).
    2. Monolayer / complementary-substrate success case (highlighting 1L detection).
    3. Realistic challenging / failure-mode case (adjacent-layer confusion or FPs).
    """
    if not frame_summaries:
        return []

    chosen: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def _pick(
        pool: Sequence[dict[str, Any]],
        key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
        role_title: str,
    ) -> dict[str, Any] | None:
        avail = [s for s in pool if s["id"] not in used_ids]
        if not avail:
            return None
        best = max(avail, key=key_fn)
        used_ids.add(best["id"])
        item = dict(best)
        item["role_title"] = role_title
        return item

    # Example 1: Rich multi-layer success case (compact crop, high per-layer accuracy)
    ex1_pool = [
        s
        for s in frame_summaries
        if s["bg_valid"]
        and len(s["gt_layers"]) >= 3
        and 0 < s["gt_bbox_max_dim"] <= 950
        and s["pred_fg_px"] > 0
        and s["fg_macro_dice_gt"] >= 0.45
        and s["pred_fg_px"] <= 2.5 * max(s["gt_fg_px"], 1)
    ]
    if not ex1_pool:
        ex1_pool = [
            s
            for s in frame_summaries
            if s["bg_valid"] and len(s["gt_layers"]) >= 2 and s["pred_fg_px"] > 0
        ]
    if not ex1_pool:
        ex1_pool = [s for s in frame_summaries if s["gt_fg_px"] > 0] or list(frame_summaries)

    ex1 = _pick(
        ex1_pool,
        key_fn=lambda s: (
            len(s["gt_layers"]) == 4,
            len(s["gt_layers"]),
            round(s["fg_macro_dice_gt"], 3),
            round(s["fg_dice_exact"], 3),
            -s["gt_bbox_max_dim"],
            s["id"],
        ),
        role_title="Multi-Layer Success",
    )
    if ex1 is not None:
        chosen.append(ex1)

    ex1_is_blue = bool(ex1 is not None and _is_blue_teal_substrate(ex1["bg_rgb"]))

    # Example 2: Clean 1L monolayer success (preferring complementary SiO2 substrate batch)
    ex2_pool = [
        s
        for s in frame_summaries
        if s["id"] not in used_ids
        and s["bg_valid"]
        and 1 in s["gt_layers"]
        and float(s["per_class_dice"].get("1", 0.0)) >= 0.50
        and 0 < s["gt_bbox_max_dim"] <= 950
        and s["pred_fg_px"] <= 2.5 * max(s["gt_fg_px"], 1)
    ]
    if not ex2_pool:
        ex2_pool = [
            s
            for s in frame_summaries
            if s["id"] not in used_ids and s["bg_valid"] and s["gt_fg_px"] > 0 and s["pred_fg_px"] > 0
        ]
    if not ex2_pool:
        ex2_pool = [s for s in frame_summaries if s["id"] not in used_ids]

    ex2 = _pick(
        ex2_pool,
        key_fn=lambda s: (
            _is_blue_teal_substrate(s["bg_rgb"]) != ex1_is_blue,
            float(s["per_class_dice"].get("1", 0.0)) >= 0.70,
            round(float(s["per_class_dice"].get("1", 0.0)), 3),
            round(s["fg_macro_dice_gt"], 3),
            len(s["gt_layers"]) >= 2,
            -s["gt_bbox_max_dim"],
            s["id"],
        ),
        role_title="Monolayer Detection",
    )
    if ex2 is not None:
        chosen.append(ex2)

    # Example 3: Realistic challenging case (adjacent-layer confusion / partial miss / FPs)
    ex3_pool = [
        s
        for s in frame_summaries
        if s["id"] not in used_ids
        and s["bg_valid"]
        and s["gt_fg_px"] >= 800
        and len(s["gt_layers"]) >= 2
        and 0 < s["gt_bbox_max_dim"] <= 950
        and s["pred_fg_px"] >= 250
        and (
            s["adjacent_confusion_px"] >= 400
            or (0.12 <= s["fg_macro_dice_gt"] <= 0.55)
            or s["pred_fg_px"] >= 1.8 * s["gt_fg_px"]
        )
    ]
    if not ex3_pool:
        ex3_pool = [
            s
            for s in frame_summaries
            if s["id"] not in used_ids
            and s["gt_fg_px"] > 0
            and s["fg_macro_dice_gt"] < 0.70
        ]
    if not ex3_pool:
        ex3_pool = [s for s in frame_summaries if s["id"] not in used_ids]

    ex3 = _pick(
        ex3_pool,
        key_fn=lambda s: (
            s["adjacent_confusion_px"] >= 500,
            0.15 <= s["fg_dice_exact"] <= 0.62,
            len(s["gt_layers"]) >= 2,
            min(s["adjacent_confusion_px"], 6000),
            -abs(s["fg_macro_dice_gt"] - 0.35),
            -s["gt_bbox_max_dim"],
            s["id"],
        ),
        role_title="Challenging Case",
    )
    if ex3 is not None:
        chosen.append(ex3)

    return chosen


def _format_compact_px(count: int) -> str:
    """Format pixel count compactly for confusion matrix cell annotations."""
    if count >= 1_000_000_000:
        return f"{count / 1e9:.2f}B"
    if count >= 1_000_000:
        return f"{count / 1e6:.2f}M"
    if count >= 1_000:
        return f"{count / 1e3:.1f}k"
    return f"{count:d}"


def _compute_roi_crop_box(
    gt_mask: np.ndarray,
    pred_instances: Sequence[Mapping[str, Any]],
    *,
    pad_px: int = 65,
    min_box_px: int = 280,
    target_aspect: float = 1.05,
) -> tuple[int, int, int, int]:
    """Compute a tight (r0, r1, c0, c1) crop framing GT flakes and nearby predictions."""
    h, w = gt_mask.shape
    fg_gt = gt_mask > 0
    rows = np.flatnonzero(fg_gt.any(axis=1))

    if rows.size > 0:
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        cols = np.flatnonzero(fg_gt[r0:r1].any(axis=0))
        c0, c1 = int(cols[0]), int(cols[-1]) + 1

        # Include nearby predicted instances without letting far-away FPs zoom out excessively
        gt_r0, gt_c0, gt_r1, gt_c1 = r0, c0, r1, c1
        near_margin = 100
        max_expand = 180
        for inst in pred_instances:
            ir0, ic0, ir1, ic1 = (int(v) for v in inst["bbox"])
            if (
                ir1 >= gt_r0 - near_margin
                and ir0 <= gt_r1 + near_margin
                and ic1 >= gt_c0 - near_margin
                and ic0 <= gt_c1 + near_margin
            ):
                r0 = min(r0, max(ir0, gt_r0 - max_expand))
                c0 = min(c0, max(ic0, gt_c0 - max_expand))
                r1 = max(r1, min(ir1, gt_r1 + max_expand))
                c1 = max(c1, min(ic1, gt_c1 + max_expand))
    elif pred_instances:
        r0 = min(int(inst["bbox"][0]) for inst in pred_instances)
        c0 = min(int(inst["bbox"][1]) for inst in pred_instances)
        r1 = max(int(inst["bbox"][2]) for inst in pred_instances)
        c1 = max(int(inst["bbox"][3]) for inst in pred_instances)
    else:
        # Center crop fallback
        box_h = min(h, 480)
        box_w = min(w, int(round(box_h * target_aspect)))
        r0 = (h - box_h) // 2
        c0 = (w - box_w) // 2
        return r0, r0 + box_h, c0, c0 + box_w

    box_h = max(r1 - r0 + 2 * pad_px, min_box_px)
    box_w = max(c1 - c0 + 2 * pad_px, int(round(box_h * target_aspect)))
    if box_w / box_h < target_aspect:
        box_w = int(round(box_h * target_aspect))
    else:
        box_h = int(round(box_w / target_aspect))

    box_h = min(box_h, h)
    box_w = min(box_w, w)

    cy = 0.5 * (r0 + r1)
    cx = 0.5 * (c0 + c1)
    nr0 = int(round(cy - box_h / 2.0))
    nc0 = int(round(cx - box_w / 2.0))
    nr0 = max(0, min(nr0, h - box_h))
    nc0 = max(0, min(nc0, w - box_w))
    return nr0, min(h, nr0 + box_h), nc0, min(w, nc0 + box_w)


def _build_mask_overlay(
    rgb_crop: np.ndarray,
    mask_crop: np.ndarray,
    alpha: float = 0.48,
) -> np.ndarray:
    """Blend color-coded 1L-4L masks onto an RGB crop."""
    out = rgb_crop.astype(np.float32).copy()
    for cls_id, hex_color in LAYER_COLORS.items():
        sel = mask_crop == cls_id
        if not np.any(sel):
            continue
        rgb_col = np.array(
            [int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)],
            dtype=np.float32,
        )
        out[sel] = (1.0 - alpha) * out[sel] + alpha * rgb_col
    return np.clip(out, 0, 255).astype(np.uint8)


def _choose_scale_bar_um(crop_w_px: int, pixel_size_um: float) -> int:
    """Pick a clean physical scale bar length (~20-30% of crop width)."""
    fov_w_um = crop_w_px * pixel_size_um
    for candidate in (100, 50, 25, 15, 10, 5):
        if candidate <= 0.34 * fov_w_um:
            return candidate
    return 5


def _add_scale_bar(
    ax: plt.Axes,
    crop_h: int,
    crop_w: int,
    pixel_size_um: float,
) -> None:
    """Draw a calibrated physical scale bar in the bottom-left corner of an image axis."""
    bar_um = _choose_scale_bar_um(crop_w, pixel_size_um)
    bar_px = bar_um / pixel_size_um
    margin_x = crop_w * 0.055
    margin_y = crop_h * 0.075
    y_pos = crop_h - margin_y
    x0 = margin_x
    x1 = x0 + bar_px
    ax.plot([x0, x1], [y_pos, y_pos], color="black", linewidth=4.8, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x1], [y_pos, y_pos], color="white", linewidth=2.4, solid_capstyle="butt", zorder=11)
    ax.text(
        0.5 * (x0 + x1),
        y_pos - crop_h * 0.035,
        f"{bar_um} \u00b5m",
        color="white",
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=12,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=(0.04, 0.07, 0.12, 0.72), edgecolor="none"),
    )


def _annotate_pred_flakes(
    ax: plt.Axes,
    pred_instances: Sequence[Mapping[str, Any]],
    crop_box: tuple[int, int, int, int],
    *,
    max_labels: int = 4,
) -> int:
    """Place compact, collision-avoided per-flake class & confidence labels inside crop."""
    r0, r1, c0, c1 = crop_box
    crop_h = r1 - r0
    crop_w = c1 - c0

    visible: list[tuple[int, float, int, float, float]] = []
    for inst in pred_instances:
        ir0, ic0, ir1, ic1 = (int(v) for v in inst["bbox"])
        ov_r0 = max(ir0, r0)
        ov_c0 = max(ic0, c0)
        ov_r1 = min(ir1, r1)
        ov_c1 = min(ic1, c1)
        if ov_r0 >= ov_r1 or ov_c0 >= ov_c1:
            continue
        sub_mask = inst["mask_crop"][
            ov_r0 - ir0 : ov_r1 - ir0, ov_c0 - ic0 : ov_c1 - ic0
        ]
        ys, xs = np.nonzero(sub_mask)
        if ys.size < 40:
            continue
        cy = float(ov_r0 - r0 + ys.mean())
        cx = float(ov_c0 - c0 + xs.mean())
        visible.append((int(ys.size), float(inst["confidence"]), int(inst["class_id"]), cx, cy))

    visible.sort(key=lambda t: (t[0], t[1]), reverse=True)
    to_label = visible[:max_labels]

    placed: list[tuple[float, float]] = []
    min_dx = crop_w * 0.28
    min_dy = crop_h * 0.14
    top_guard_y = crop_h * 0.18

    offsets = [
        (0.0, -0.09),
        (0.0, 0.10),
        (0.14, -0.10),
        (-0.14, -0.10),
        (0.16, 0.12),
        (-0.16, 0.12),
        (0.0, -0.20),
        (0.0, 0.20),
        (0.24, 0.0),
        (-0.24, 0.0),
    ]

    for _, conf, cls_id, cx, cy in to_label:
        tx, ty = cx, cy
        best_pos = (
            float(np.clip(cx, crop_w * 0.14, crop_w * 0.86)),
            float(np.clip(cy, top_guard_y, crop_h * 0.88)),
        )
        for ox, oy in offsets:
            cand_x = float(np.clip(cx + ox * crop_w, crop_w * 0.15, crop_w * 0.85))
            cand_y = float(np.clip(cy + oy * crop_h, top_guard_y, crop_h * 0.88))
            collides = any(
                abs(cand_x - px) < min_dx and abs(cand_y - py) < min_dy
                for px, py in placed
            )
            if not collides:
                best_pos = (cand_x, cand_y)
                break

        tx, ty = best_pos
        placed.append((tx, ty))

        dist = float(np.hypot(tx - cx, ty - cy))
        edge_col = LAYER_COLORS.get(cls_id, "#FFFFFF")
        if dist > max(18.0, 0.05 * crop_w):
            ax.annotate(
                f"{cls_id}L {conf:.2f}",
                xy=(cx, cy),
                xytext=(tx, ty),
                color="white",
                fontsize=7.4,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=14,
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor=(0.05, 0.08, 0.14, 0.84),
                    edgecolor=edge_col,
                    linewidth=1.1,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color="white",
                    linewidth=0.85,
                    alpha=0.85,
                    shrinkA=2,
                    shrinkB=2,
                ),
            )
        else:
            ax.text(
                tx,
                ty,
                f"{cls_id}L {conf:.2f}",
                color="white",
                fontsize=7.4,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=14,
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor=(0.05, 0.08, 0.14, 0.84),
                    edgecolor=edge_col,
                    linewidth=1.1,
                ),
            )

    return len(visible)


def plot_gmm_evaluation_figure(
    detector: ContrastGMMDetector,
    pixel_metrics: Mapping[str, Any],
    flake_metrics: Mapping[str, Any],
    selected_examples: Sequence[Mapping[str, Any]],
    *,
    project_root: Path,
    pixel_size_um: float,
    num_classes: int,
    class_names: dict[int, str],
    min_area_px: int,
    output_path: Path,
    split_name: str,
) -> list[dict[str, Any]]:
    """Generate publication-ready 2-row evaluation figure and return enriched example metadata."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "savefig.facecolor": "white",
        }
    )

    n_imgs = int(pixel_metrics["num_images"])
    split_title = "Held-Out Test Set" if split_name == "test" else "Validation Set"

    fig = plt.figure(figsize=(19.2, 10.2), dpi=200)
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.32, 1.0],
        hspace=0.34,
        left=0.045,
        right=0.975,
        top=0.90,
        bottom=0.09,
    )

    # ------------------------------------------------------------------
    # Top Row: Panel A (Confusion Matrix) & Panel B (Per-Layer Bar Chart)
    # ------------------------------------------------------------------
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[0],
        width_ratios=[1.0, 1.48],
        wspace=0.22,
    )

    # Panel A: Row-normalized 5x5 pixel confusion matrix
    ax_cm = fig.add_subplot(gs_top[0, 0])
    cm = np.asarray(pixel_metrics["confusion_matrix"], dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm.astype(np.float64) / row_sums.astype(np.float64)) * 100.0

    im_cm = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    ax_cm.grid(False)
    ax_cm.set_xticks(range(num_classes))
    ax_cm.set_yticks(range(num_classes))
    ax_cm.set_xticklabels(CM_CLASS_LABELS[:num_classes], fontsize=10.2, fontweight="bold")
    ax_cm.set_yticklabels(CM_CLASS_LABELS[:num_classes], fontsize=10.2, fontweight="bold")
    ax_cm.set_xlabel("Predicted Class", fontsize=10.8, fontweight="bold", labelpad=6)
    ax_cm.set_ylabel("Ground-Truth Class", fontsize=10.8, fontweight="bold", labelpad=6)
    ax_cm.set_title(
        f"A. Row-Normalized Pixel Confusion Matrix ({split_title}, N = {n_imgs:,})",
        fontsize=11.6,
        fontweight="bold",
        pad=10,
    )

    # Crisp cell separator lines
    for edge in np.arange(-0.5, num_classes, 1.0):
        ax_cm.axhline(edge, color="white", linewidth=1.2, zorder=3)
        ax_cm.axvline(edge, color="white", linewidth=1.2, zorder=3)

    for r in range(num_classes):
        for c in range(num_classes):
            pct = float(cm_pct[r, c])
            cnt = int(cm[r, c])
            text_color = "white" if pct >= 52.0 else "#0F172A"
            sub_color = "#E2E8F0" if pct >= 52.0 else "#475569"
            ax_cm.text(
                c,
                r - 0.12,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=9.6,
                fontweight="bold" if r == c else "normal",
                color=text_color,
                zorder=5,
            )
            ax_cm.text(
                c,
                r + 0.22,
                f"({_format_compact_px(cnt)})",
                ha="center",
                va="center",
                fontsize=7.4,
                color=sub_color,
                zorder=5,
            )

    cbar = fig.colorbar(im_cm, ax=ax_cm, fraction=0.046, pad=0.035)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=9.8, fontweight="bold", labelpad=6)
    cbar.ax.tick_params(labelsize=9.0)

    # Panel B: Per-Layer Pixel & Flake Detection Bar Chart
    ax_bar = fig.add_subplot(gs_top[0, 1])
    x_labels = [
        "1L\nMonolayer",
        "2L\nBilayer",
        "3L\nTrilayer",
        "4L\nQuadlayer",
        "FG Macro\n(1L\u20134L)",
    ]
    px_per = pixel_metrics["per_class"]
    fl_per = flake_metrics["per_class"]
    px_fg = pixel_metrics["foreground_macro"]
    fl_fg = flake_metrics["foreground_macro"]

    metric_series = [
        (
            "Pixel IoU",
            "#1D4ED8",
            [float(px_per[str(c)]["iou"]) for c in (1, 2, 3, 4)] + [float(px_fg["iou"])],
        ),
        (
            "Pixel Dice",
            "#38BDF8",
            [float(px_per[str(c)]["dice"]) for c in (1, 2, 3, 4)] + [float(px_fg["dice"])],
        ),
        (
            "Flake F1 (IoU\u22650.5)",
            "#059669",
            [float(fl_per[str(c)]["f1"]) for c in (1, 2, 3, 4)] + [float(fl_fg["f1"])],
        ),
        (
            "Flake PR-AUC",
            "#D97706",
            [float(fl_per[str(c)]["pr_auc"]) for c in (1, 2, 3, 4)] + [float(fl_fg["pr_auc"])],
        ),
    ]

    x = np.arange(len(x_labels), dtype=np.float64)
    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]

    ax_bar.axvspan(3.5, 4.5, color="#F1F5F9", alpha=0.9, zorder=0)
    ax_bar.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.15, zorder=1)
    ax_bar.yaxis.grid(True, linestyle="-", alpha=0.85, zorder=0)
    ax_bar.xaxis.grid(False)

    for (label, color, vals), off in zip(metric_series, offsets):
        bars = ax_bar.bar(
            x + off,
            vals,
            width=bar_w,
            label=label,
            color=color,
            edgecolor="#1E293B",
            linewidth=0.65,
            zorder=3,
        )
        for rect, v in zip(bars, vals):
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 0.014,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0F172A",
                zorder=5,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(x_labels, fontsize=10.0, fontweight="bold")
    ax_bar.set_xlim(-0.55, 4.55)
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bar.set_ylabel("Score (0.0 \u2013 1.0)", fontsize=10.8, fontweight="bold")
    ax_bar.set_title(
        f"B. Per-Layer Pixel Segmentation & Flake Detection Performance ({split_title})",
        fontsize=11.6,
        fontweight="bold",
        pad=10,
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(
        loc="upper center",
        ncol=4,
        fontsize=9.1,
        columnspacing=1.1,
        handlelength=1.4,
        bbox_to_anchor=(0.5, 0.99),
    )

    # ------------------------------------------------------------------
    # Bottom Row: Panel C — 3 Qualitative Test-Set Examples (GT vs Pred)
    # ------------------------------------------------------------------
    n_ex = max(len(selected_examples), 1)
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1,
        n_ex,
        subplot_spec=outer[1],
        wspace=0.11,
    )

    enriched_examples: list[dict[str, Any]] = []
    pair_headers: list[tuple[plt.Axes, plt.Axes, str]] = []

    for ex_idx, ex in enumerate(selected_examples):
        img_rgb = _load_rgb_image(_resolve_repo_path(ex["image"], project_root))
        gt_mask = _load_semantic_mask(_resolve_repo_path(ex["mask"], project_root))
        res = detector.predict(img_rgb)
        pred_mask = res["pred_mask"]
        pred_instances = res["pred_instances"]

        # Exact single-image flake TP/FP/FN counts
        img_fl_eval = FlakeDetectionEvaluator(
            num_classes=num_classes,
            iou_threshold=0.50,
            min_area_px=min_area_px,
            class_names=class_names,
        )
        img_fl_eval.update(pred_mask, gt_mask, pred_instances=pred_instances)
        img_fl = img_fl_eval.compute()["per_class"]
        gt_fl_cnt = sum(int(v["gt_flakes"]) for v in img_fl.values())
        pred_fl_cnt = sum(int(v["pred_flakes"]) for v in img_fl.values())
        tp_fl_cnt = sum(int(v["tp"]) for v in img_fl.values())
        fp_fl_cnt = sum(int(v["fp"]) for v in img_fl.values())
        fn_fl_cnt = sum(int(v["fn"]) for v in img_fl.values())

        crop_box = _compute_roi_crop_box(gt_mask, pred_instances)
        r0, r1, c0, c1 = crop_box
        rgb_crop = img_rgb[r0:r1, c0:c1]
        gt_crop = gt_mask[r0:r1, c0:c1]
        pred_crop = pred_mask[r0:r1, c0:c1]
        crop_h, crop_w = rgb_crop.shape[:2]

        gt_overlay = _build_mask_overlay(rgb_crop, gt_crop, alpha=0.48)
        pred_overlay = _build_mask_overlay(rgb_crop, pred_crop, alpha=0.48)

        regime = _substrate_regime_label(res["bg_rgb"])
        fov_w_um = crop_w * pixel_size_um
        fov_h_um = crop_h * pixel_size_um
        role = str(ex.get("role_title", f"Example {ex_idx + 1}"))
        header_text = (
            f"C{ex_idx + 1}. {role} \u00b7 {ex['id'][:8]}\u2026 "
            f"({regime}, {fov_w_um:.0f}\u00d7{fov_h_um:.0f} \u00b5m)"
        )

        gs_pair = gridspec.GridSpecFromSubplotSpec(
            1,
            2,
            subplot_spec=gs_bot[0, ex_idx],
            wspace=0.04,
        )
        ax_gt = fig.add_subplot(gs_pair[0, 0])
        ax_pr = fig.add_subplot(gs_pair[0, 1])
        pair_headers.append((ax_gt, ax_pr, header_text))

        ax_gt.imshow(gt_overlay)
        ax_pr.imshow(pred_overlay)

        for ax_sub, sub_title in ((ax_gt, "Ground Truth Overlay"), (ax_pr, "Contrast-GMM Prediction")):
            ax_sub.set_xticks([])
            ax_sub.set_yticks([])
            ax_sub.grid(False)
            ax_sub.set_title(sub_title, fontsize=9.2, fontweight="bold", pad=4, color="#334155")
            for spine in ax_sub.spines.values():
                spine.set_edgecolor("#475569")
                spine.set_linewidth(1.0)

        # Crisp contours for GT and Prediction
        for cls_id, hex_color in LAYER_COLORS.items():
            if np.any(gt_crop == cls_id):
                for contour in find_contours((gt_crop == cls_id).astype(float), 0.5):
                    ax_gt.plot(contour[:, 1], contour[:, 0], color=hex_color, linewidth=1.2, alpha=0.95)
            if np.any(pred_crop == cls_id):
                for contour in find_contours((pred_crop == cls_id).astype(float), 0.5):
                    ax_pr.plot(contour[:, 1], contour[:, 0], color=hex_color, linewidth=1.2, alpha=0.95)

        _add_scale_bar(ax_gt, crop_h, crop_w, pixel_size_um)

        gt_layer_str = ", ".join(f"{c}L" for c in ex["gt_layers"]) if ex["gt_layers"] else "None"
        ax_gt.text(
            0.03,
            0.965,
            f"GT: {gt_layer_str} ({gt_fl_cnt} flake{'s' if gt_fl_cnt != 1 else ''})",
            transform=ax_gt.transAxes,
            color="white",
            fontsize=7.6,
            fontweight="bold",
            ha="left",
            va="top",
            zorder=15,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(0.05, 0.08, 0.14, 0.80), edgecolor="none"),
        )

        visible_cnt = _annotate_pred_flakes(ax_pr, pred_instances, crop_box, max_labels=4)
        extra_str = f" (+{visible_cnt - 4} unlabeled)" if visible_cnt > 4 else ""
        badge_fs = 6.9 if visible_cnt > 4 else 7.6
        ax_pr.text(
            0.03,
            0.965,
            f"FG Dice {ex['fg_dice_exact']:.2f} | TP {tp_fl_cnt} FP {fp_fl_cnt} FN {fn_fl_cnt}{extra_str}",
            transform=ax_pr.transAxes,
            color="white",
            fontsize=badge_fs,
            fontweight="bold",
            ha="left",
            va="top",
            zorder=15,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(0.05, 0.08, 0.14, 0.80), edgecolor="none"),
        )

        enriched_examples.append(
            {
                "panel": f"C{ex_idx + 1}",
                "role": role,
                "id": ex["id"],
                "substrate_regime": regime,
                "bg_rgb": [float(v) for v in res["bg_rgb"]],
                "gt_layers": list(ex["gt_layers"]),
                "img_fg_dice_exact": float(ex["fg_dice_exact"]),
                "img_fg_macro_dice_gt": float(ex["fg_macro_dice_gt"]),
                "gt_flakes": int(gt_fl_cnt),
                "pred_flakes": int(pred_fl_cnt),
                "tp_flakes": int(tp_fl_cnt),
                "fp_flakes": int(fp_fl_cnt),
                "fn_flakes": int(fn_fl_cnt),
                "roi_bbox": [int(r0), int(c0), int(r1), int(c1)],
            }
        )

    # Draw canvas once so imshow aspect-adjusted positions are finalized, then place crisp pair headers
    fig.canvas.draw()
    for ax_gt, ax_pr, header_text in pair_headers:
        p_gt = ax_gt.get_position()
        p_pr = ax_pr.get_position()
        mid_x = 0.5 * (p_gt.x0 + p_pr.x1)
        top_y = max(p_gt.y1, p_pr.y1) + 0.028
        fig.text(
            mid_x,
            top_y,
            header_text,
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color="#0F172A",
        )

    # Shared layer legend below Panel C
    legend_handles = [
        mpatches.Patch(
            facecolor=LAYER_COLORS[c],
            edgecolor="#1E293B",
            linewidth=0.85,
            label=LAYER_SHORT_LABELS[c],
        )
        for c in (1, 2, 3, 4)
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=10.0,
        bbox_to_anchor=(0.5, 0.008),
        title="Graphene Layer Thickness Overlay Color Key (Box Labels Show Predicted Class & Stage B Confidence)",
        title_fontsize=9.4,
    )

    tau = detector.config.mahalanobis_threshold
    p_fg = detector.config.fp_prob_threshold
    fig.suptitle(
        rf"Physics-Informed Contrast-GMM Baseline Evaluation ({split_title}, $N = {n_imgs:,}$ Frames) "
        rf"— Tuned $\tau = {tau:.1f},\; p_{{\mathrm{{fg}}}} \geq {p_fg:.2f}$ | "
        f"FG Macro Px Dice = {px_fg['dice']:.3f}, Flake F1 = {fl_fg['f1']:.3f}, PR-AUC = {fl_fg['pr_auc']:.3f}",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
        color="#0F172A",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved evaluation figure -> {_to_rel_posix(output_path, project_root)}")
    return enriched_examples


# ---------------------------------------------------------------------------
# Model Runner: Contrast-GMM (Step 2)
# ---------------------------------------------------------------------------


def run_contrast_gmm_pipeline(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    splits_data: Mapping[str, Any],
    project_root: Path,
) -> None:
    """Fit/load, tune, evaluate, export JSON metrics, and plot Contrast-GMM baseline."""
    t_total0 = time.perf_counter()

    num_classes = int(cfg["model"]["num_classes"])
    class_names = {int(k): str(v) for k, v in cfg["data"]["classes"].items()}
    pixel_size_um = float(cfg["data"]["pixel_size_um"])
    gmm_cfg = ContrastGMMConfig.from_dict(cfg)
    min_area_px = int(gmm_cfg.min_area_px)

    train_records = list(splits_data["splits"]["train_fit"])
    val_records = list(splits_data["splits"]["val"])
    test_records = list(splits_data["splits"]["test"])

    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError(f"--max-images must be positive, got {args.max_images}.")
        print(
            f"[Warning] --max-images={args.max_images} active: slicing evaluated val/test splits "
            "(quick dev run; omit --max-images for full official benchmark)."
        )
        val_records = val_records[: args.max_images]
        test_records = test_records[: args.max_images]

    default_ckpt = project_root / "outputs" / "checkpoints" / "contrast_gmm.joblib"
    ckpt_path = (
        _resolve_repo_path(args.checkpoint, project_root)
        if args.checkpoint is not None
        else default_ckpt
    )

    metadata_dir = _resolve_repo_path(cfg["data"]["metadata_dir"], project_root)
    metrics_filename = (
        "baseline_gmm_metrics.json"
        if args.split == "test"
        else "baseline_gmm_val_metrics.json"
    )
    metrics_path = metadata_dir / metrics_filename

    fit_s = 0.0
    val_sweep_s = 0.0
    val_sweep_summary: dict[str, Any]

    if args.skip_fit:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--skip-fit was specified, but checkpoint was not found at {ckpt_path}"
            )
        print(f"[Model] Loading existing checkpoint from {_to_rel_posix(ckpt_path, project_root)}...")
        detector = ContrastGMMDetector.load(ckpt_path)
        t_sw0 = time.perf_counter()
        ablation = compute_val_stage_ablation_only(
            detector,
            val_records,
            project_root,
            num_classes=num_classes,
            class_names=class_names,
            min_area_px=min_area_px,
        )
        val_sweep_s = time.perf_counter() - t_sw0
        preserved_sweep: dict[str, Any] | None = None
        if metrics_path.exists() and args.max_images is None:
            try:
                with metrics_path.open("r", encoding="utf-8") as f:
                    prev_metrics = json.load(f)
                prev_t = prev_metrics.get("tuned_thresholds", {})
                prev_sw = prev_metrics.get("val_sweep_summary", {})
                if (
                    abs(float(prev_t.get("mahalanobis_threshold", -1.0)) - float(detector.config.mahalanobis_threshold)) < 1e-6
                    and abs(float(prev_t.get("fp_prob_threshold", -1.0)) - float(detector.config.fp_prob_threshold)) < 1e-6
                    and prev_sw.get("top_5")
                ):
                    preserved_sweep = dict(prev_sw)
                    preserved_sweep["stage_a_vs_stage_ab_ablation_val"] = ablation
                    prev_timing = prev_metrics.get("timing_s", {})
                    fit_s = float(prev_timing.get("fit_s", 0.0))
                    val_sweep_s = float(prev_timing.get("val_sweep_s", val_sweep_s))
            except Exception:
                preserved_sweep = None
        val_sweep_summary = (
            preserved_sweep
            if preserved_sweep is not None
            else {
                "skipped_fit_and_sweep": True,
                "top_5": [],
                "stage_a_vs_stage_ab_ablation_val": ablation,
            }
        )
    else:
        detector = ContrastGMMDetector(gmm_cfg)
        train_img_paths = [_resolve_repo_path(r["image"], project_root) for r in train_records]
        train_msk_paths = [_resolve_repo_path(r["mask"], project_root) for r in train_records]
        print(
            f"[Fit] Fitting ContrastGMMDetector on {len(train_img_paths)} train-fit images "
            f"(n_components={gmm_cfg.n_components_per_class}, bg_b_min_valid={gmm_cfg.bg_b_min_valid})..."
        )
        t_fit0 = time.perf_counter()
        detector.fit(train_img_paths, train_msk_paths)
        fit_s = time.perf_counter() - t_fit0
        print(
            f"[Fit] Finished in {fit_s:.1f}s | valid={detector.fit_summary_['num_images_valid']}/"
            f"{detector.fit_summary_['num_images_total']} frames | "
            f"Stage B proposals={detector.fit_summary_['num_stage_b_proposals']:,}"
        )

        t_sw0 = time.perf_counter()
        tau_star, p_star, val_sweep_summary = sweep_contrast_gmm_thresholds(
            detector,
            val_records,
            project_root,
            num_classes=num_classes,
            class_names=class_names,
            min_area_px=min_area_px,
        )
        val_sweep_s = time.perf_counter() - t_sw0

        detector.config.mahalanobis_threshold = tau_star
        detector.config.fp_prob_threshold = p_star
        detector.save(ckpt_path)
        print(
            f"[Checkpoint] Updated thresholds (tau={tau_star:.1f}, p_fg={p_star:.2f}) "
            f"& saved checkpoint -> {_to_rel_posix(ckpt_path, project_root)}"
        )

    # ------------------------------------------------------------------
    # Evaluate Tuned Detector on Validation Split
    # ------------------------------------------------------------------
    print(f"\n[Eval] Running tuned Contrast-GMM on Validation split ({len(val_records)} images)...")
    val_px, val_fl, val_lat, val_diag, val_summaries = evaluate_contrast_gmm_split(
        detector,
        val_records,
        project_root,
        split_label="val",
        num_classes=num_classes,
        class_names=class_names,
        min_area_px=min_area_px,
        collect_frame_summaries=(args.split == "val"),
    )
    val_md = format_metrics_markdown(val_px, val_fl, latency_ms=val_lat["mean"])
    print(f"\n=== Validation Split Metrics ({len(val_records)} images) ===")
    print(val_md)
    print(
        f"Validation Latency: mean={val_lat['mean']:.2f} ms | "
        f"median={val_lat['median']:.2f} ms | p95={val_lat['p95']:.2f} ms "
        f"({val_lat['fps_mean']:.2f} FPS)"
    )

    # ------------------------------------------------------------------
    # Evaluate Tuned Detector on Official Held-Out Test Split (when --split test)
    # ------------------------------------------------------------------
    test_metrics_block: dict[str, Any] | None = None
    test_md: str | None = None
    plot_px = val_px
    plot_fl = val_fl
    plot_summaries = val_summaries
    test_eval_s = 0.0

    if args.split == "test":
        print(f"\n[Eval] Running tuned Contrast-GMM on Held-Out Test split ({len(test_records)} images)...")
        test_px, test_fl, test_lat, test_diag, test_summaries = evaluate_contrast_gmm_split(
            detector,
            test_records,
            project_root,
            split_label="test",
            num_classes=num_classes,
            class_names=class_names,
            min_area_px=min_area_px,
            collect_frame_summaries=True,
        )
        test_eval_s = float(test_lat["total_eval_wall_s"])
        test_md = format_metrics_markdown(test_px, test_fl, latency_ms=test_lat["mean"])
        print("\n=== Official Held-Out Test Split Metrics ===")
        print(test_md)
        print(
            f"Test Latency: mean={test_lat['mean']:.2f} ms | "
            f"median={test_lat['median']:.2f} ms | p95={test_lat['p95']:.2f} ms "
            f"({test_lat['fps_mean']:.2f} FPS)"
        )
        test_metrics_block = {
            "pixel": test_px,
            "flake": test_fl,
            "latency_ms": test_lat,
            "diagnostics": test_diag,
        }
        plot_px = test_px
        plot_fl = test_fl
        plot_summaries = test_summaries

    # ------------------------------------------------------------------
    # Publication-Ready Figure Export
    # ------------------------------------------------------------------
    plot_s = 0.0
    qualitative_meta: list[dict[str, Any]] = []
    fig_path = (
        project_root / "outputs" / "figures" / "04_gmm_baseline_evaluation.png"
        if args.split == "test"
        else project_root / "outputs" / "figures" / "04_gmm_baseline_val_evaluation.png"
    )
    if not args.no_plot:
        t_plt0 = time.perf_counter()
        selected_examples = select_qualitative_examples(plot_summaries)
        qualitative_meta = plot_gmm_evaluation_figure(
            detector,
            plot_px,
            plot_fl,
            selected_examples,
            project_root=project_root,
            pixel_size_um=pixel_size_um,
            num_classes=num_classes,
            class_names=class_names,
            min_area_px=min_area_px,
            output_path=fig_path,
            split_name=args.split,
        )
        plot_s = time.perf_counter() - t_plt0
        if test_metrics_block is not None:
            test_metrics_block["qualitative_examples"] = qualitative_meta

    # ------------------------------------------------------------------
    # Structured JSON Metrics Export
    # ------------------------------------------------------------------
    eval_run_wall_s = time.perf_counter() - t_total0
    val_eval_s = float(val_lat["total_eval_wall_s"])
    total_s = round(fit_s + val_sweep_s + val_eval_s + test_eval_s + plot_s, 3)
    payload: dict[str, Any] = {
        "model": "contrast_gmm",
        "evaluated_split": args.split,
        "checkpoint_path": _to_rel_posix(ckpt_path, project_root),
        "splits_path": _to_rel_posix(metadata_dir / "splits.json", project_root),
        "max_images_override": args.max_images,
        "config": asdict(detector.config),
        "fit_summary": detector.fit_summary_,
        "tuned_thresholds": {
            "mahalanobis_threshold": float(detector.config.mahalanobis_threshold),
            "fp_prob_threshold": float(detector.config.fp_prob_threshold),
            "selection_criterion": "val_foreground_macro_flake_f1 (tie-break: val_foreground_macro_pixel_dice)",
        },
        "split_counts": {
            "train_fit": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "val_sweep_summary": val_sweep_summary,
        "val_metrics": {
            "pixel": val_px,
            "flake": val_fl,
            "latency_ms": val_lat,
            "diagnostics": val_diag,
        },
        "test_metrics": test_metrics_block,
        "val_markdown_summary": val_md,
        "markdown_summary": test_md if test_md is not None else val_md,
        "timing_s": {
            "fit_s": round(float(fit_s), 3),
            "val_sweep_s": round(float(val_sweep_s), 3),
            "val_eval_s": round(val_eval_s, 3),
            "test_eval_s": round(float(test_eval_s), 3),
            "plot_s": round(float(plot_s), 3),
            "total_s": float(total_s),
            "eval_run_wall_s": round(float(eval_run_wall_s), 3),
        },
    }

    _write_json(payload, metrics_path)
    print(f"[Export] Saved strictly valid JSON metrics -> {_to_rel_posix(metrics_path, project_root)}")
    print(f"[Done] Pipeline stage sum: {total_s:.1f}s (current invocation wall time: {eval_run_wall_s:.1f}s)")


# ---------------------------------------------------------------------------
# Model Runner: PyTorch GrapheneUNet (Step 3)
# ---------------------------------------------------------------------------


def _resolve_torch_device(device_arg: str) -> Any:
    """Resolve CLI ``--device`` string into a validated ``torch.device``."""
    import torch

    requested = str(device_arg).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested --device {device_arg!r}, but CUDA is not available in this environment."
        )
    return device


def evaluate_unet_split(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    project_root: Path,
    *,
    split_label: str,
    num_classes: int,
    class_names: dict[int, str],
    patch_size: int,
    eval_stride: int,
    eval_batch_size: int,
    min_area_px: int,
    contrast_clip: tuple[float, float],
    apply_flat_field: bool,
    flat_field_sigma: float,
    device: Any,
    use_amp: bool,
    iou_threshold: float = 0.50,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], dict[str, Any]]:
    """Evaluate a PyTorch GrapheneUNet on a full split using streaming accumulators."""
    from graphene_pipeline.dataset import GrapheneFullImageDataset
    from graphene_pipeline.models.unet import predict_full_image

    img_paths = [_resolve_repo_path(r["image"], project_root) for r in records]
    msk_paths = [_resolve_repo_path(r["mask"], project_root) for r in records]
    img_ids = [str(r["id"]) for r in records]

    dataset = GrapheneFullImageDataset(
        img_paths,
        msk_paths,
        image_ids=img_ids,
        apply_flat_field=apply_flat_field,
        flat_field_sigma=flat_field_sigma,
        contrast_clip=contrast_clip,
    )

    px_eval = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_eval = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        min_area_px=min_area_px,
        class_names=class_names,
    )

    latencies_ms: list[float] = []
    total_tiles = 0

    t_wall0 = time.perf_counter()
    for idx in tqdm(
        range(len(dataset)),
        desc=f"Eval {split_label:<10s}",
        unit="img",
        ascii=True,
        ncols=100,
    ):
        contrast_hwc, gt_mask, _ = dataset.get_raw_pair(idx)
        res = predict_full_image(
            model,
            contrast_hwc,
            patch_size=patch_size,
            stride=eval_stride,
            batch_size=eval_batch_size,
            device=device,
            use_amp=use_amp,
            min_area_px=min_area_px,
        )
        px_eval.update(res["pred_mask"], gt_mask)
        fl_eval.update(res["pred_mask"], gt_mask, prob_map=res["prob_map"])
        latencies_ms.append(float(res["latency_ms"]))
        total_tiles += int(res["num_tiles"])

    wall_s = time.perf_counter() - t_wall0
    pixel_metrics = px_eval.compute()
    flake_metrics = fl_eval.compute()
    latency_stats = _summarize_latency(latencies_ms, wall_s)
    n_imgs = max(len(records), 1)
    diagnostics = {
        "total_tiles": int(total_tiles),
        "mean_tiles_per_image": float(total_tiles / n_imgs),
        "amp_enabled": bool(use_amp),
        "patch_size": int(patch_size),
        "eval_stride": int(eval_stride),
        "eval_batch_size": int(eval_batch_size),
        "min_area_px": int(min_area_px),
    }
    return pixel_metrics, flake_metrics, latency_stats, diagnostics


def plot_baseline_vs_unet_comparison(
    gmm_metrics: Mapping[str, Any],
    unet_metrics: Mapping[str, Any],
    *,
    output_path: Path,
    project_root: Path,
) -> None:
    """Export publication-grade Contrast-GMM vs. PyTorch U-Net test benchmark comparison."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.4,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "savefig.facecolor": "white",
        }
    )

    gmm_test = gmm_metrics["test_metrics"]
    unet_test = unet_metrics["test_metrics"]

    gmm_px_per = gmm_test["pixel"]["per_class"]
    gmm_px_fg = gmm_test["pixel"]["foreground_macro"]
    gmm_fl_per = gmm_test["flake"]["per_class"]
    gmm_fl_fg = gmm_test["flake"]["foreground_macro"]
    gmm_lat = float(gmm_test["latency_ms"]["mean"])

    unet_px_per = unet_test["pixel"]["per_class"]
    unet_px_fg = unet_test["pixel"]["foreground_macro"]
    unet_fl_per = unet_test["flake"]["per_class"]
    unet_fl_fg = unet_test["flake"]["foreground_macro"]
    unet_lat = float(unet_test["latency_ms"]["mean"])

    n_imgs = int(unet_test["pixel"]["num_images"])
    param_m = float(unet_metrics.get("parameter_count", 0)) / 1e6
    unet_dev = str(unet_metrics.get("device_name", unet_metrics.get("device", "CPU")))

    fig = plt.figure(figsize=(17.6, 7.0), dpi=200)
    gs = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.05, 1.35],
        wspace=0.22,
        left=0.055,
        right=0.975,
        top=0.76,
        bottom=0.13,
    )

    # ------------------------------------------------------------------
    # Panel A: Headline FG Macro (1L-4L) Grouped Comparison + Delta Badges
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    headline_labels = [
        "Pixel\nIoU",
        "Pixel\nDice",
        "Flake F1\n(IoU\u22650.5)",
        "Flake\nPR-AUC",
    ]
    gmm_vals = [
        float(gmm_px_fg["iou"]),
        float(gmm_px_fg["dice"]),
        float(gmm_fl_fg["f1"]),
        float(gmm_fl_fg["pr_auc"]),
    ]
    unet_vals = [
        float(unet_px_fg["iou"]),
        float(unet_px_fg["dice"]),
        float(unet_fl_fg["f1"]),
        float(unet_fl_fg["pr_auc"]),
    ]

    x_a = np.arange(len(headline_labels), dtype=np.float64)
    w_a = 0.34

    ax_a.yaxis.grid(True, linestyle="-", alpha=0.85, zorder=0)
    ax_a.xaxis.grid(False)

    bars_gmm = ax_a.bar(
        x_a - w_a / 2.0,
        gmm_vals,
        width=w_a,
        label=f"Contrast-GMM ({gmm_lat:.1f} ms/img CPU)",
        color="#64748B",
        edgecolor="#1E293B",
        linewidth=0.7,
        zorder=3,
    )
    bars_unet = ax_a.bar(
        x_a + w_a / 2.0,
        unet_vals,
        width=w_a,
        label=f"PyTorch U-Net ({unet_lat:.1f} ms/img, {unet_dev})",
        color="#2563EB",
        edgecolor="#1E293B",
        linewidth=0.7,
        zorder=3,
    )

    for idx_m, (r_g, r_u, vg, vu) in enumerate(zip(bars_gmm, bars_unet, gmm_vals, unet_vals)):
        ax_a.text(
            r_g.get_x() + r_g.get_width() / 2.0,
            vg + 0.015,
            f"{vg:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#334155",
            zorder=5,
        )
        ax_a.text(
            r_u.get_x() + r_u.get_width() / 2.0,
            vu + 0.015,
            f"{vu:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#1D4ED8",
            zorder=5,
        )
        delta = vu - vg
        badge_bg = "#DCFCE7" if delta >= 0.0 else "#FEE2E2"
        badge_fg = "#166534" if delta >= 0.0 else "#991B1B"
        badge_edge = "#16A34A" if delta >= 0.0 else "#DC2626"
        ax_a.text(
            x_a[idx_m],
            max(vg, vu) + 0.075,
            f"\u0394 {delta:+.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=badge_fg,
            zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=badge_bg,
                edgecolor=badge_edge,
                linewidth=0.85,
            ),
        )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(headline_labels, fontsize=9.8, fontweight="bold")
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Foreground Macro Score (0.0 \u2013 1.0)", fontsize=10.4, fontweight="bold")
    ax_a.set_title(
        "A. Headline Foreground Macro (1L\u20134L) Comparison",
        fontsize=11.4,
        fontweight="bold",
        pad=46,
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower center", ncol=1, fontsize=8.8, bbox_to_anchor=(0.5, 1.02))

    # ------------------------------------------------------------------
    # Panel B: Per-Layer Delta (U-Net minus Contrast-GMM)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    layer_labels = [
        "1L\nMonolayer",
        "2L\nBilayer",
        "3L\nTrilayer",
        "4L\nQuadlayer",
        "FG Macro\n(1L\u20134L)",
    ]
    delta_series = [
        (
            "Pixel IoU",
            "#1D4ED8",
            [float(unet_px_per[str(c)]["iou"]) - float(gmm_px_per[str(c)]["iou"]) for c in (1, 2, 3, 4)]
            + [float(unet_px_fg["iou"]) - float(gmm_px_fg["iou"])],
        ),
        (
            "Pixel Dice",
            "#38BDF8",
            [float(unet_px_per[str(c)]["dice"]) - float(gmm_px_per[str(c)]["dice"]) for c in (1, 2, 3, 4)]
            + [float(unet_px_fg["dice"]) - float(gmm_px_fg["dice"])],
        ),
        (
            "Flake F1",
            "#059669",
            [float(unet_fl_per[str(c)]["f1"]) - float(gmm_fl_per[str(c)]["f1"]) for c in (1, 2, 3, 4)]
            + [float(unet_fl_fg["f1"]) - float(gmm_fl_fg["f1"])],
        ),
        (
            "Flake PR-AUC",
            "#D97706",
            [float(unet_fl_per[str(c)]["pr_auc"]) - float(gmm_fl_per[str(c)]["pr_auc"]) for c in (1, 2, 3, 4)]
            + [float(unet_fl_fg["pr_auc"]) - float(gmm_fl_fg["pr_auc"])],
        ),
    ]

    x_b = np.arange(len(layer_labels), dtype=np.float64)
    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]

    all_deltas = [v for _, _, vals in delta_series for v in vals]
    y_min = min(-0.08, min(all_deltas) - 0.07)
    y_max = max(0.14, max(all_deltas) + 0.09)
    y_span = max(y_max - y_min, 0.2)

    ax_b.axvspan(3.5, 4.5, color="#F1F5F9", alpha=0.9, zorder=0)
    ax_b.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
    ax_b.axhline(0.0, color="#0F172A", linewidth=1.15, zorder=2)
    ax_b.yaxis.grid(True, linestyle="-", alpha=0.85, zorder=0)
    ax_b.xaxis.grid(False)

    for (label, color, vals), off in zip(delta_series, offsets):
        bars = ax_b.bar(
            x_b + off,
            vals,
            width=bar_w,
            label=label,
            color=color,
            edgecolor="#1E293B",
            linewidth=0.65,
            zorder=3,
        )
        for rect, dv in zip(bars, vals):
            pad = 0.022 * y_span
            y_txt = dv + pad if dv >= 0.0 else dv - pad
            va = "bottom" if dv >= 0.0 else "top"
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_txt,
                f"{dv:+.2f}",
                ha="center",
                va=va,
                fontsize=7.9,
                fontweight="bold",
                color="#0F172A",
                zorder=5,
            )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(layer_labels, fontsize=9.8, fontweight="bold")
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_ylim(y_min, y_max)
    ax_b.set_ylabel("Score Delta (U-Net \u2212 Contrast-GMM)", fontsize=10.4, fontweight="bold")
    ax_b.set_title(
        "B. Per-Layer Gain / Delta (PyTorch U-Net minus Contrast-GMM)",
        fontsize=11.4,
        fontweight="bold",
        pad=46,
    )
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="lower center",
        ncol=4,
        fontsize=8.9,
        columnspacing=1.0,
        handlelength=1.4,
        bbox_to_anchor=(0.5, 1.04),
    )

    fig.suptitle(
        f"Held-Out Test Benchmark (N = {n_imgs:,} Frames): Physics Contrast-GMM vs. "
        f"PyTorch U-Net ({param_m:.2f}M Params) | "
        f"Latency: {gmm_lat:.1f} vs. {unet_lat:.1f} ms/img",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
        color="#0F172A",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved comparison figure -> {_to_rel_posix(output_path, project_root)}")


def run_unet_evaluation(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    splits_data: Mapping[str, Any],
    project_root: Path,
) -> None:
    """Load trained PyTorch GrapheneUNet, evaluate on val/test splits, export JSON & comparison plot."""
    import torch
    from graphene_pipeline.models.unet import load_unet_checkpoint

    t_total0 = time.perf_counter()

    default_ckpt = project_root / "outputs" / "checkpoints" / "unet_best.pt"
    ckpt_path = (
        _resolve_repo_path(args.checkpoint, project_root)
        if args.checkpoint is not None
        else default_ckpt
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"U-Net checkpoint not found at {ckpt_path}. "
            f"Train the model first via `python scripts/train.py --config {args.config}` "
            "or provide a valid path with `--checkpoint`."
        )

    device = _resolve_torch_device(getattr(args, "device", "auto"))
    device_name = (
        str(
            torch.cuda.get_device_name(
                device.index if device.index is not None else torch.cuda.current_device()
            )
        )
        if device.type == "cuda" and torch.cuda.is_available()
        else "CPU"
    )

    model, ckpt_meta = load_unet_checkpoint(ckpt_path, map_location=device)
    param_count = int(model.count_parameters())
    ckpt_epoch = int(ckpt_meta.get("epoch", 0))

    num_classes = int(cfg["model"].get("num_classes", 5))
    if int(model.num_classes) != num_classes:
        raise ValueError(
            f"Loaded U-Net checkpoint has num_classes={model.num_classes}, which does not "
            f"match config model.num_classes={num_classes}."
        )
    class_names = {int(k): str(v) for k, v in cfg["data"]["classes"].items()}
    patch_size = int(cfg["data"].get("patch_size", 256))

    prep_cfg = cfg.get("preprocessing", {}) or {}
    apply_flat_field = bool(prep_cfg.get("flat_field_correction", False))
    flat_field_sigma = float(prep_cfg.get("flat_field_sigma", 50.0))

    train_cfg = cfg.get("training", {}) or {}
    eval_stride = int(train_cfg.get("eval_stride", 192))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 16))
    min_area_px = int(train_cfg.get("min_area_px", 200))
    contrast_clip_raw = train_cfg.get("contrast_clip", [-0.5, 1.0])
    contrast_clip = (float(contrast_clip_raw[0]), float(contrast_clip_raw[1]))
    use_amp = bool(train_cfg.get("use_amp", True)) and (device.type == "cuda")

    train_records = list(splits_data["splits"]["train_fit"])
    val_records = list(splits_data["splits"]["val"])
    test_records = list(splits_data["splits"]["test"])

    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError(f"--max-images must be positive, got {args.max_images}.")
        print(
            f"[Warning] --max-images={args.max_images} active: slicing evaluated val/test splits "
            "(quick dev run; omit --max-images for full official benchmark)."
        )
        val_records = val_records[: args.max_images]
        test_records = test_records[: args.max_images]

    metadata_dir = _resolve_repo_path(cfg["data"]["metadata_dir"], project_root)
    if getattr(args, "metrics_out", None) is not None:
        metrics_path = _resolve_repo_path(args.metrics_out, project_root)
    else:
        metrics_filename = "unet_metrics.json" if args.split == "test" else "unet_val_metrics.json"
        metrics_path = metadata_dir / metrics_filename

    print(
        f"[Model] Loaded GrapheneUNet from {_to_rel_posix(ckpt_path, project_root)} "
        f"(epoch={ckpt_epoch}, params={param_count:,}, device={device} [{device_name}], amp={use_amp})"
    )

    # ------------------------------------------------------------------
    # Evaluate U-Net on Validation Split
    # ------------------------------------------------------------------
    print(f"\n[Eval] Running GrapheneUNet on Validation split ({len(val_records)} images)...")
    val_px, val_fl, val_lat, val_diag = evaluate_unet_split(
        model,
        val_records,
        project_root,
        split_label="val",
        num_classes=num_classes,
        class_names=class_names,
        patch_size=patch_size,
        eval_stride=eval_stride,
        eval_batch_size=eval_batch_size,
        min_area_px=min_area_px,
        contrast_clip=contrast_clip,
        apply_flat_field=apply_flat_field,
        flat_field_sigma=flat_field_sigma,
        device=device,
        use_amp=use_amp,
    )
    val_md = format_metrics_markdown(val_px, val_fl, latency_ms=val_lat["mean"])
    print(f"\n=== U-Net Validation Split Metrics ({len(val_records)} images) ===")
    print(val_md)
    print(
        f"Validation Latency: mean={val_lat['mean']:.2f} ms | "
        f"median={val_lat['median']:.2f} ms | p95={val_lat['p95']:.2f} ms "
        f"({val_lat['fps_mean']:.2f} FPS)"
    )

    # ------------------------------------------------------------------
    # Evaluate U-Net on Official Held-Out Test Split (when --split test)
    # ------------------------------------------------------------------
    test_metrics_block: dict[str, Any] | None = None
    test_md: str | None = None
    test_eval_s = 0.0

    if args.split == "test":
        print(f"\n[Eval] Running GrapheneUNet on Held-Out Test split ({len(test_records)} images)...")
        test_px, test_fl, test_lat, test_diag = evaluate_unet_split(
            model,
            test_records,
            project_root,
            split_label="test",
            num_classes=num_classes,
            class_names=class_names,
            patch_size=patch_size,
            eval_stride=eval_stride,
            eval_batch_size=eval_batch_size,
            min_area_px=min_area_px,
            contrast_clip=contrast_clip,
            apply_flat_field=apply_flat_field,
            flat_field_sigma=flat_field_sigma,
            device=device,
            use_amp=use_amp,
        )
        test_eval_s = float(test_lat["total_eval_wall_s"])
        test_md = format_metrics_markdown(test_px, test_fl, latency_ms=test_lat["mean"])
        print("\n=== U-Net Official Held-Out Test Split Metrics ===")
        print(test_md)
        print(
            f"Test Latency: mean={test_lat['mean']:.2f} ms | "
            f"median={test_lat['median']:.2f} ms | p95={test_lat['p95']:.2f} ms "
            f"({test_lat['fps_mean']:.2f} FPS)"
        )
        test_metrics_block = {
            "pixel": test_px,
            "flake": test_fl,
            "latency_ms": test_lat,
            "diagnostics": test_diag,
        }

    # ------------------------------------------------------------------
    # Structured JSON Metrics Export & Optional Comparison Plot
    # ------------------------------------------------------------------
    val_eval_s = float(val_lat["total_eval_wall_s"])
    plot_s = 0.0

    payload: dict[str, Any] = {
        "model": "unet",
        "evaluated_split": args.split,
        "checkpoint_path": _to_rel_posix(ckpt_path, project_root),
        "splits_path": _to_rel_posix(metadata_dir / "splits.json", project_root),
        "max_images_override": args.max_images,
        "device": str(device),
        "device_name": device_name,
        "amp_enabled": bool(use_amp),
        "parameter_count": param_count,
        "checkpoint_epoch": ckpt_epoch,
        "model_config": dict(ckpt_meta.get("model_config", model.config.to_dict())),
        "inference_config": {
            "patch_size": patch_size,
            "eval_stride": eval_stride,
            "eval_batch_size": eval_batch_size,
            "min_area_px": min_area_px,
            "contrast_clip": list(contrast_clip),
            "apply_flat_field": apply_flat_field,
            "flat_field_sigma": flat_field_sigma,
            "use_amp": use_amp,
        },
        "split_counts": {
            "train_fit": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "val_metrics": {
            "pixel": val_px,
            "flake": val_fl,
            "latency_ms": val_lat,
            "diagnostics": val_diag,
        },
        "test_metrics": test_metrics_block,
        "val_markdown_summary": val_md,
        "markdown_summary": test_md if test_md is not None else val_md,
        "timing_s": {
            "val_eval_s": round(val_eval_s, 3),
            "test_eval_s": round(test_eval_s, 3),
            "plot_s": 0.0,
            "eval_run_wall_s": 0.0,
        },
    }

    baseline_path = metadata_dir / "baseline_gmm_metrics.json"
    if not args.no_plot and args.split == "test" and baseline_path.is_file():
        if args.max_images is not None:
            print(
                f"[Plot] Skipping 06_baseline_vs_unet_comparison.png because "
                f"--max-images={args.max_images} evaluates a partial subset rather than "
                "all 1,362 official test images."
            )
        else:
            t_plt0 = time.perf_counter()
            with baseline_path.open("r", encoding="utf-8") as f:
                gmm_metrics = json.load(f)
            if gmm_metrics.get("test_metrics") is not None:
                comp_fig_path = (
                    project_root / "outputs" / "figures" / "06_baseline_vs_unet_comparison.png"
                )
                plot_baseline_vs_unet_comparison(
                    gmm_metrics,
                    payload,
                    output_path=comp_fig_path,
                    project_root=project_root,
                )
            plot_s = time.perf_counter() - t_plt0

    eval_run_wall_s = time.perf_counter() - t_total0
    payload["timing_s"]["plot_s"] = round(float(plot_s), 3)
    payload["timing_s"]["eval_run_wall_s"] = round(float(eval_run_wall_s), 3)

    _write_json(payload, metrics_path)
    print(f"[Export] Saved strictly valid JSON metrics -> {_to_rel_posix(metrics_path, project_root)}")
    print(f"[Done] U-Net evaluation wall time: {eval_run_wall_s:.1f}s")


# Clean dispatch registry supporting both physics baseline (Step 2) and PyTorch U-Net (Step 3)
MODEL_RUNNERS: dict[
    str,
    Callable[[argparse.Namespace, Mapping[str, Any], Mapping[str, Any], Path], None],
] = {
    "contrast_gmm": run_contrast_gmm_pipeline,
    "unet": run_unet_evaluation,
}


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Fit, tune, and evaluate graphene flake detection models on deterministic splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML experiment config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="contrast_gmm",
        choices=sorted(MODEL_RUNNERS.keys()),
        help="Model family to evaluate (default: contrast_gmm).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Target evaluation split: 'val' (85 images) or 'test' (val + all 1,362 test images).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path (load with --skip-fit or --model unet, or save destination when fitting).",
    )
    parser.add_argument(
        "--skip-fit",
        action="store_true",
        help="Load an existing checkpoint without refitting or running the validation threshold sweep.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for PyTorch models: 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default=None,
        help="Optional override output path for exported JSON metrics (used by --model unet).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on evaluated val/test images for quick development checks.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the evaluation figure.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI main entry point."""
    _configure_stdout()
    args = parse_args(argv)

    config_path = _resolve_repo_path(args.config, PROJECT_ROOT)
    cfg = _load_config(config_path)
    splits_data = load_or_create_splits(cfg, PROJECT_ROOT)

    runner = MODEL_RUNNERS[args.model]
    runner(args, cfg, splits_data, PROJECT_ROOT)


if __name__ == "__main__":
    main()
