"""CLI entry point for end-to-end graphene flake detection, characterization, and Raman ranking.

Runs either the Step 3 PyTorch U-Net (``--model unet``) or the Step 2 physics-based
Contrast-GMM detector (``--model contrast_gmm``) on a single microscopy frame, a
directory of frames, or an official validation/test split from ``splits.json``.

Pipeline stages:
1. Full-frame segmentation & probability/instance extraction.
2. Physics-informed flake characterization (calibrated area/axes, morphology,
   optical contrast statistics, substrate lighting regime, interior cleanliness,
   and composite Raman/AFM verification priority) via ``graphene_pipeline.analyze``.
3. Deterministic Top-K candidate filtering & ranking + CSV/JSON catalog export.
4. Optional ground-truth cross-check (``--verify-gt``) computing exact instance
   IoU >= 0.50 (same layer) and IoU >= 0.30 (any graphene foreground) Precision@K.
5. Publication-ready Raman/AFM targeting contact sheet (Figure 08).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

if sys.platform == "win32":
    # Prevent Anaconda MKL + PyTorch duplicate OpenMP runtime aborts on Windows.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Configure headless Matplotlib backend before importing pyplot.
import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from PIL import Image
from skimage.measure import find_contours
from skimage.measure import label as cc_label
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from graphene_pipeline.analyze import (  # noqa: E402
    AnalysisConfig,
    FlakeRecord,
    export_catalog_csv,
    export_raman_shortlist,
    extract_flakes_from_prediction,
    rank_raman_candidates,
)
from graphene_pipeline.dataset import image_to_contrast  # noqa: E402

SUPPORTED_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
)

# Consistent publication-ready layer palette matching Figures 01-07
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
SCORE_COMPONENT_COLORS: dict[str, str] = {
    "confidence": "#2563EB",   # Royal blue
    "cleanliness": "#10B981",  # Emerald teal
    "area": "#F59E0B",         # Amber gold
    "shape": "#8B5CF6",        # Soft violet
}


@dataclass(frozen=True)
class FrameSpec:
    """Resolved input image frame with optional ground-truth semantic mask path."""

    image_id: str
    image_path: Path
    mask_path: Path | None = None


# ---------------------------------------------------------------------------
# I/O, Path Resolution, and Formatting Utilities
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


def _resolve_existing_input_path(path_str: str | Path, project_root: Path) -> Path:
    """Resolve an input file/directory relative to CWD first, then project_root."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    repo_candidate = project_root / p
    if repo_candidate.exists():
        return repo_candidate.resolve()
    return repo_candidate


def _to_rel_posix(path: Path, project_root: Path) -> str:
    """Convert path to a clean POSIX string relative to project_root when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Expected YAML mapping in {config_path}, got {type(cfg).__name__}."
        )
    return cfg


def _load_rgb_image(path: Path) -> np.ndarray:
    """Load an RGB microscopy image safely using a deterministic context manager."""
    with Image.open(path) as im:
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        return np.array(rgb, dtype=np.uint8, copy=True)


def _load_semantic_mask(path: Path) -> np.ndarray:
    """Load a 2D uint8 semantic segmentation mask safely using a context manager."""
    with Image.open(path) as im:
        arr = np.array(im, copy=True)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D semantic mask at {path}, got shape {arr.shape}.")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _short_layer_tag(layer_label: str, class_id: int) -> str:
    """Convert '1L_monolayer' -> '1L' cleanly."""
    if "_" in layer_label:
        return layer_label.split("_", 1)[0]
    return f"{class_id}L"


def _summarize_latency(latencies_ms: Sequence[float], wall_s: float) -> dict[str, float]:
    """Compute summary latency statistics in ms/image."""
    if not latencies_ms:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
            "fps_mean": 0.0,
            "total_wall_s": round(float(wall_s), 3),
        }
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean": round(mean_ms, 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95.0)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
        "fps_mean": round(float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0, 3),
        "total_wall_s": round(float(wall_s), 3),
    }


# ---------------------------------------------------------------------------
# Input Frame Discovery (Single Image, Directory, or Official Split)
# ---------------------------------------------------------------------------


def collect_frames(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    project_root: Path,
) -> tuple[list[FrameSpec], str]:
    """Resolve input frames from ``--input`` or ``--split`` (read-only on splits.json)."""
    frames: list[FrameSpec] = []

    if args.input is not None:
        in_path = _resolve_existing_input_path(args.input, project_root)
        if not in_path.exists():
            raise FileNotFoundError(f"Input path not found: {in_path}")

        if in_path.is_file():
            if in_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                raise ValueError(
                    f"Unsupported image extension {in_path.suffix!r} for {in_path}. "
                    f"Supported: {sorted(SUPPORTED_IMAGE_EXTS)}."
                )
            frames = [FrameSpec(image_id=in_path.stem, image_path=in_path, mask_path=None)]
            source_desc = f"file:{_to_rel_posix(in_path, project_root)}"
        elif in_path.is_dir():
            img_files = sorted(
                p
                for p in in_path.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
            )
            if not img_files:
                raise FileNotFoundError(
                    f"No supported image files ({sorted(SUPPORTED_IMAGE_EXTS)}) found in {in_path}."
                )
            seen_ids: dict[str, int] = {}
            for p in img_files:
                base_id = p.stem
                if base_id in seen_ids:
                    seen_ids[base_id] += 1
                    img_id = f"{base_id}_{seen_ids[base_id]}"
                else:
                    seen_ids[base_id] = 0
                    img_id = base_id
                frames.append(FrameSpec(image_id=img_id, image_path=p, mask_path=None))
            source_desc = f"dir:{_to_rel_posix(in_path, project_root)}"
        else:
            raise ValueError(f"Input path is neither a file nor a directory: {in_path}")
    else:
        split_name = str(args.split)
        metadata_dir = _resolve_repo_path(cfg["data"]["metadata_dir"], project_root)
        splits_path = metadata_dir / "splits.json"
        if not splits_path.is_file():
            raise FileNotFoundError(
                f"Official splits file not found at {splits_path}. "
                "Generate splits first via `scripts/evaluate.py`."
            )
        with splits_path.open("r", encoding="utf-8") as f:
            splits_data = json.load(f)

        splits_map = splits_data.get("splits", {})
        if split_name not in splits_map or not isinstance(splits_map[split_name], list):
            raise ValueError(
                f"Split {split_name!r} not found in {splits_path}. "
                f"Available: {sorted(splits_map.keys())}."
            )

        for rec in splits_map[split_name]:
            img_path = _resolve_repo_path(rec["image"], project_root)
            msk_raw = rec.get("mask")
            msk_path = _resolve_repo_path(msk_raw, project_root) if msk_raw else None
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image in split '{split_name}': {img_path}")
            frames.append(
                FrameSpec(
                    image_id=str(rec["id"]),
                    image_path=img_path,
                    mask_path=msk_path if (msk_path is not None and msk_path.is_file()) else None,
                )
            )
        source_desc = f"split:{split_name}"

    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError(f"--max-images must be a positive integer, got {args.max_images}.")
        frames = frames[: args.max_images]

    if not frames:
        raise ValueError("No images selected for inference.")

    return frames, source_desc


# ---------------------------------------------------------------------------
# Exact Flake Mask Recovery & Ground-Truth Candidate Verification
# ---------------------------------------------------------------------------


def _trim_instance_crop(
    bbox: Sequence[int],
    mask_crop: np.ndarray,
) -> tuple[tuple[int, int, int, int], np.ndarray, int] | None:
    """Trim an instance mask_crop to its exact tight non-empty bounding box."""
    r0, c0 = int(bbox[0]), int(bbox[1])
    crop_bool = np.asarray(mask_crop, dtype=bool)
    rows = np.flatnonzero(crop_bool.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(crop_bool.any(axis=0))
    sr0, sr1 = int(rows[0]), int(rows[-1]) + 1
    sc0, sc1 = int(cols[0]), int(cols[-1]) + 1
    trimmed = np.ascontiguousarray(crop_bool[sr0:sr1, sc0:sc1])
    abs_bbox = (r0 + sr0, c0 + sc0, r0 + sr1, c0 + sc1)
    return abs_bbox, trimmed, int(np.count_nonzero(trimmed))


def _recover_target_flake_masks(
    frame_flakes: Sequence[FlakeRecord],
    pred_mask: np.ndarray,
    *,
    target_layers: set[int],
    pred_instances: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Recover exact tight boolean ``mask_crop`` arrays for target-layer flakes.

    Stores only tight bounding-box boolean masks for target-layer candidates so memory
    stays minimal (<10 MB across hundreds of full-resolution microscopy frames) while
    enabling exact pixel IoU ground-truth verification and exact Figure 08 contours.
    """
    relevant = [f for f in frame_flakes if f.class_id in target_layers]
    if not relevant:
        return {}

    recovered: dict[str, np.ndarray] = {}

    if pred_instances is not None:
        # Index trimmed instances by exact (class_id, area_px, r0, c0, r1, c1)
        inst_buckets: dict[tuple[int, int, int, int, int, int], list[np.ndarray]] = defaultdict(list)
        for inst in pred_instances:
            cid = int(inst["class_id"])
            if cid not in target_layers:
                continue
            if "bbox" in inst and ("mask_crop" in inst or "binary_mask" in inst):
                crop_key = "mask_crop" if "mask_crop" in inst else "binary_mask"
                trimmed_res = _trim_instance_crop(inst["bbox"], inst[crop_key])
            elif "mask" in inst:
                trimmed_res = _trim_instance_crop((0, 0), inst["mask"])
            else:
                continue
            if trimmed_res is None:
                continue
            (ar0, ac0, ar1, ac1), trimmed_mask, area_px = trimmed_res
            inst_buckets[(cid, area_px, ar0, ac0, ar1, ac1)].append(trimmed_mask)

        for rec in relevant:
            key = (
                rec.class_id,
                rec.area_px,
                rec.bbox_r0,
                rec.bbox_c0,
                rec.bbox_r1,
                rec.bbox_c1,
            )
            bucket = inst_buckets.get(key)
            if bucket:
                recovered[rec.flake_id] = bucket.pop(0)
                continue
            # Defensive fallback to semantic mask slice
            sub = pred_mask[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1] == rec.class_id
            recovered[rec.flake_id] = np.ascontiguousarray(sub, dtype=bool)
        return recovered

    # Semantic mask path (PyTorch U-Net): isolate exact 8-connected component within bbox
    for rec in relevant:
        r0, c0, r1, c1 = rec.bbox_r0, rec.bbox_c0, rec.bbox_r1, rec.bbox_c1
        sub = pred_mask[r0:r1, c0:c1] == rec.class_id
        labeled = cc_label(sub, connectivity=2)
        areas = np.bincount(labeled.ravel())

        best_crop: np.ndarray | None = None
        best_dist = float("inf")
        target_h = r1 - r0
        target_w = c1 - c0

        for comp_id in range(1, areas.size):
            if int(areas[comp_id]) != rec.area_px:
                continue
            comp_mask = labeled == comp_id
            ys, xs = np.nonzero(comp_mask)
            if (
                int(ys.min()) == 0
                and int(ys.max()) == target_h - 1
                and int(xs.min()) == 0
                and int(xs.max()) == target_w - 1
            ):
                cy = r0 + float(ys.mean())
                cx = c0 + float(xs.mean())
                dist = math.hypot(cx - rec.centroid_x_px, cy - rec.centroid_y_px)
                if dist < best_dist:
                    best_dist = dist
                    best_crop = comp_mask

        if best_crop is None:
            # Fallback: largest component matching area or closest centroid
            best_comp = int(np.argmax(areas[1:])) + 1 if areas.size > 1 else 0
            best_crop = (labeled == best_comp) if best_comp > 0 else sub

        recovered[rec.flake_id] = np.ascontiguousarray(best_crop, dtype=bool)

    return recovered


def verify_candidates_against_gt(
    candidates: Sequence[FlakeRecord],
    flake_masks: Mapping[str, np.ndarray],
    mask_paths: Mapping[str, Path | None],
    *,
    num_classes: int,
    class_names: Mapping[int, str],
    target_layers: Sequence[int],
    same_class_iou_thresh: float = 0.50,
    any_fg_iou_thresh: float = 0.30,
) -> dict[str, Any]:
    """Cross-check Top-K Raman candidates against GT semantic masks via exact pixel IoU.

    Evaluates every candidate in rank order (1..K) with strict 1-to-1 GT claiming:
    1. Exact same-class GT connected components at ``IoU >= same_class_iou_thresh``
       (default ``0.50``) -> **Top-K Precision@K**.
    2. Any graphene foreground GT connected components (per-class ``1..num_classes-1``
       and multi-class binary foreground ``gt_mask > 0`` fallback) at
       ``IoU >= any_fg_iou_thresh`` (default ``0.30``) -> **Any-FG Precision@K**.
       Already-claimed GT components cannot be double-counted by split or overlapping
       lower-ranked predictions (flagged as ``status="duplicate_gt_match"``).
    """
    gt_cache: dict[
        str,
        tuple[
            np.ndarray,
            dict[int, tuple[np.ndarray, np.ndarray]],
            tuple[np.ndarray, np.ndarray],
        ],
    ] = {}
    matched_same_class_gt: set[tuple[str, int, int]] = set()
    claimed_any_fg_gt: set[tuple[str, int, int]] = set()
    claimed_binary_fg: set[tuple[str, int]] = set()
    per_candidate: list[dict[str, Any]] = []

    def _get_gt_bundle(
        image_id: str,
    ) -> (
        tuple[
            np.ndarray,
            dict[int, tuple[np.ndarray, np.ndarray]],
            tuple[np.ndarray, np.ndarray],
        ]
        | None
    ):
        if image_id in gt_cache:
            return gt_cache[image_id]
        m_path = mask_paths.get(image_id)
        if m_path is None or not m_path.is_file():
            return None
        gt_mask = _load_semantic_mask(m_path)
        per_cls: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for cid in np.unique(gt_mask):
            c_int = int(cid)
            if 1 <= c_int < num_classes:
                lbl = cc_label(gt_mask == c_int, connectivity=2)
                per_cls[c_int] = (lbl, np.bincount(lbl.ravel()))
        fg_lbl = cc_label(gt_mask > 0, connectivity=2)
        fg_bundle = (fg_lbl, np.bincount(fg_lbl.ravel()))
        bundle = (gt_mask, per_cls, fg_bundle)
        gt_cache[image_id] = bundle
        return bundle

    evaluated_count = 0
    exact_matches = 0
    any_fg_matches = 0

    for rank_idx, cand in enumerate(candidates, start=1):
        rank_val = int(cand.rank) if cand.rank is not None else rank_idx
        bundle = _get_gt_bundle(cand.image_id)
        mask_crop = flake_masks.get(cand.flake_id)

        if bundle is None or mask_crop is None:
            per_candidate.append(
                {
                    "rank": rank_val,
                    "flake_id": cand.flake_id,
                    "image_id": cand.image_id,
                    "pred_class_id": int(cand.class_id),
                    "pred_layer": _short_layer_tag(cand.layer_label, cand.class_id),
                    "gt_available": False,
                    "gt_same_class_iou": 0.0,
                    "gt_any_fg_iou": 0.0,
                    "gt_dominant_class_id": 0,
                    "gt_dominant_class_label": "unavailable",
                    "verified_exact": False,
                    "verified_any_fg": False,
                    "status": "gt_unavailable",
                }
            )
            continue

        evaluated_count += 1
        gt_mask, per_cls_cc, (fg_lbl, fg_areas) = bundle
        r0, c0, r1, c1 = cand.bbox_r0, cand.bbox_c0, cand.bbox_r1, cand.bbox_c1
        pred_area = int(np.count_nonzero(mask_crop))

        gt_crop = gt_mask[r0:r1, c0:c1]
        ov_vals = gt_crop[mask_crop]
        ov_counts = np.bincount(ov_vals, minlength=num_classes)
        dominant_cid = int(np.argmax(ov_counts))
        fg_counts = ov_counts[1:]
        dominant_fg_cid = int(np.argmax(fg_counts)) + 1 if int(fg_counts.sum()) > 0 else 0

        # 1. Exact same-class GT connected-component IoU (1-to-1 greedy matching)
        best_same_raw_iou = 0.0
        best_same_unmatched_iou = 0.0
        best_same_unmatched_gt_id = -1
        hit_claimed_same_gt = False

        same_entry = per_cls_cc.get(cand.class_id)
        if same_entry is not None and pred_area > 0:
            lbl_same, areas_same = same_entry
            lbl_crop = lbl_same[r0:r1, c0:c1]
            ov_ids, ov_cnts = np.unique(lbl_crop[mask_crop], return_counts=True)
            for gt_id_raw, inter_raw in zip(ov_ids, ov_cnts):
                gt_id = int(gt_id_raw)
                if gt_id == 0:
                    continue
                inter = int(inter_raw)
                union = pred_area + int(areas_same[gt_id]) - inter
                iou = float(inter / union) if union > 0 else 0.0
                if iou > best_same_raw_iou:
                    best_same_raw_iou = iou
                if (cand.image_id, cand.class_id, gt_id) in matched_same_class_gt:
                    if iou >= same_class_iou_thresh:
                        hit_claimed_same_gt = True
                elif iou > best_same_unmatched_iou:
                    best_same_unmatched_iou = iou
                    best_same_unmatched_gt_id = gt_id

        verified_exact = bool(
            best_same_unmatched_gt_id > 0
            and best_same_unmatched_iou >= same_class_iou_thresh
        )
        if verified_exact:
            exact_key = (cand.image_id, cand.class_id, best_same_unmatched_gt_id)
            matched_same_class_gt.add(exact_key)
            claimed_any_fg_gt.add(exact_key)
            reported_same_iou = best_same_unmatched_iou
            exact_matches += 1
        else:
            reported_same_iou = best_same_raw_iou

        # 2. Any graphene foreground IoU with 1-to-1 GT claiming
        best_any_fg_raw_iou = reported_same_iou if verified_exact else 0.0
        best_any_fg_unmatched_iou = 0.0
        best_fg_class_id = cand.class_id if verified_exact else dominant_fg_cid
        best_fg_claim_mode: str | None = None
        best_fg_claim_per_cls: tuple[str, int, int] | None = None
        best_fg_claim_bin: tuple[tuple[str, int], set[tuple[str, int, int]]] | None = None
        hit_claimed_any_fg = False

        if verified_exact and reported_same_iou >= any_fg_iou_thresh:
            verified_any_fg = True
            reported_any_fg_iou = reported_same_iou
            any_fg_matches += 1
        else:
            # 2a. Per-class GT components (skipping already-claimed components)
            for cid, (lbl_c, areas_c) in per_cls_cc.items():
                lbl_crop = lbl_c[r0:r1, c0:c1]
                ov_ids, ov_cnts = np.unique(lbl_crop[mask_crop], return_counts=True)
                for gt_id_raw, inter_raw in zip(ov_ids, ov_cnts):
                    gt_id = int(gt_id_raw)
                    if gt_id == 0:
                        continue
                    inter = int(inter_raw)
                    union = pred_area + int(areas_c[gt_id]) - inter
                    iou = float(inter / union) if union > 0 else 0.0
                    if iou > best_any_fg_raw_iou:
                        best_any_fg_raw_iou = iou
                    key = (cand.image_id, cid, gt_id)
                    if key in claimed_any_fg_gt:
                        if iou >= any_fg_iou_thresh:
                            hit_claimed_any_fg = True
                        continue
                    if iou > best_any_fg_unmatched_iou:
                        best_any_fg_unmatched_iou = iou
                        best_fg_class_id = cid
                        best_fg_claim_mode = "per_class"
                        best_fg_claim_per_cls = key
                        best_fg_claim_bin = None

            # 2b. Binary foreground fallback for multi-class straddling predictions
            fg_crop = fg_lbl[r0:r1, c0:c1]
            ov_fg_ids, ov_fg_cnts = np.unique(fg_crop[mask_crop], return_counts=True)
            for gt_id_raw, inter_raw in zip(ov_fg_ids, ov_fg_cnts):
                fg_id = int(gt_id_raw)
                if fg_id == 0:
                    continue
                inter = int(inter_raw)
                union = pred_area + int(fg_areas[fg_id]) - inter
                iou = float(inter / union) if union > 0 else 0.0
                if iou > best_any_fg_raw_iou:
                    best_any_fg_raw_iou = iou

                in_this_fg = mask_crop & (fg_crop == fg_id)
                overlapping_per_cls: set[tuple[str, int, int]] = set()
                for cid, (lbl_c, _) in per_cls_cc.items():
                    cid_ids = np.unique(lbl_c[r0:r1, c0:c1][in_this_fg])
                    for c_gt_id_raw in cid_ids:
                        c_gt_id = int(c_gt_id_raw)
                        if c_gt_id > 0:
                            overlapping_per_cls.add((cand.image_id, cid, c_gt_id))

                bin_key = (cand.image_id, fg_id)
                is_claimed = (bin_key in claimed_binary_fg) or any(
                    k in claimed_any_fg_gt for k in overlapping_per_cls
                )
                if is_claimed:
                    if iou >= any_fg_iou_thresh:
                        hit_claimed_any_fg = True
                    continue

                if iou > best_any_fg_unmatched_iou:
                    best_any_fg_unmatched_iou = iou
                    if dominant_fg_cid > 0:
                        best_fg_class_id = dominant_fg_cid
                    best_fg_claim_mode = "binary_fg"
                    best_fg_claim_per_cls = None
                    best_fg_claim_bin = (bin_key, overlapping_per_cls)

            verified_any_fg = bool(best_any_fg_unmatched_iou >= any_fg_iou_thresh)
            if verified_any_fg:
                any_fg_matches += 1
                reported_any_fg_iou = best_any_fg_unmatched_iou
                if best_fg_claim_mode == "per_class" and best_fg_claim_per_cls is not None:
                    claimed_any_fg_gt.add(best_fg_claim_per_cls)
                elif best_fg_claim_mode == "binary_fg" and best_fg_claim_bin is not None:
                    bin_key, overlapping_per_cls = best_fg_claim_bin
                    claimed_binary_fg.add(bin_key)
                    claimed_any_fg_gt.update(overlapping_per_cls)
            else:
                reported_any_fg_iou = best_any_fg_raw_iou

        if verified_exact:
            status = "verified_exact"
        elif verified_any_fg:
            status = (
                "verified_fg_partial"
                if best_fg_class_id == cand.class_id
                else "verified_fg_layer_shift"
            )
        elif hit_claimed_same_gt or hit_claimed_any_fg:
            status = "duplicate_gt_match"
        else:
            status = "false_positive"

        gt_label_cid = best_fg_class_id if verified_any_fg and best_fg_class_id > 0 else dominant_cid
        per_candidate.append(
            {
                "rank": rank_val,
                "flake_id": cand.flake_id,
                "image_id": cand.image_id,
                "pred_class_id": int(cand.class_id),
                "pred_layer": _short_layer_tag(cand.layer_label, cand.class_id),
                "gt_available": True,
                "gt_same_class_iou": round(float(reported_same_iou), 4),
                "gt_any_fg_iou": round(float(reported_any_fg_iou), 4),
                "gt_dominant_class_id": int(gt_label_cid),
                "gt_dominant_class_label": str(class_names.get(gt_label_cid, f"class_{gt_label_cid}")),
                "verified_exact": verified_exact,
                "verified_any_fg": verified_any_fg,
                "status": status,
            }
        )

    precision_at_k = float(exact_matches / evaluated_count) if evaluated_count > 0 else 0.0
    any_fg_precision_at_k = (
        float(any_fg_matches / evaluated_count) if evaluated_count > 0 else 0.0
    )

    return {
        "k": int(len(candidates)),
        "evaluated_candidates": int(evaluated_count),
        "target_layers": [int(c) for c in target_layers],
        "same_class_iou_threshold": float(same_class_iou_thresh),
        "any_fg_iou_threshold": float(any_fg_iou_thresh),
        "exact_matches": int(exact_matches),
        "any_fg_matches": int(any_fg_matches),
        "precision_at_k": round(precision_at_k, 4),
        "any_fg_precision_at_k": round(any_fg_precision_at_k, 4),
        "per_candidate": per_candidate,
    }


# ---------------------------------------------------------------------------
# Model Loading & End-to-End Inference Runners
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


def run_model_inference(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    analysis_cfg: AnalysisConfig,
    frames: Sequence[FrameSpec],
    *,
    target_layers: Sequence[int],
    project_root: Path,
) -> tuple[list[FlakeRecord], dict[str, np.ndarray], list[float], dict[str, Any]]:
    """Run full-frame inference and flake characterization across all frames."""
    prep_cfg = cfg.get("preprocessing", {}) or {}
    train_cfg = cfg.get("training", {}) or {}
    data_cfg = cfg.get("data", {}) or {}

    apply_flat_field = bool(prep_cfg.get("flat_field_correction", False))
    flat_field_sigma = float(prep_cfg.get("flat_field_sigma", 50.0))
    contrast_clip_raw = train_cfg.get("contrast_clip", [-0.5, 1.0])
    contrast_clip = (float(contrast_clip_raw[0]), float(contrast_clip_raw[1]))

    target_layer_set = set(int(c) for c in target_layers)
    all_flakes: list[FlakeRecord] = []
    target_masks: dict[str, np.ndarray] = {}
    latencies_ms: list[float] = []

    if args.model == "unet":
        import torch
        from graphene_pipeline.models.unet import load_unet_checkpoint, predict_full_image

        default_ckpt = project_root / "outputs" / "checkpoints" / "unet_best.pt"
        ckpt_path = (
            _resolve_repo_path(args.checkpoint, project_root)
            if args.checkpoint is not None
            else default_ckpt
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"U-Net checkpoint not found at {ckpt_path}. "
                "Provide a valid path via `--checkpoint`."
            )

        device = _resolve_torch_device(args.device)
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
        patch_size = int(data_cfg.get("patch_size", 256))
        eval_stride = int(train_cfg.get("eval_stride", 192))
        eval_batch_size = int(train_cfg.get("eval_batch_size", 16))
        min_area_px = int(analysis_cfg.min_area_px)
        use_amp = bool(train_cfg.get("use_amp", True)) and (device.type == "cuda")

        print(
            f"[Model] Loaded GrapheneUNet from {_to_rel_posix(ckpt_path, project_root)} "
            f"(epoch={int(ckpt_meta.get('epoch', 0))}, params={model.count_parameters():,}, "
            f"device={device} [{device_name}], amp={use_amp})"
        )

        pbar = tqdm(
            frames,
            desc="Infer U-Net",
            unit="img",
            ascii=True,
            ncols=100,
            disable=not sys.stderr.isatty(),
        )
        for spec in pbar:
            img_rgb = _load_rgb_image(spec.image_path)
            t0 = time.perf_counter()
            contrast_hwc = image_to_contrast(
                img_rgb,
                apply_flat_field=apply_flat_field,
                flat_field_sigma=flat_field_sigma,
                contrast_clip=contrast_clip,
            )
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
            frame_flakes = extract_flakes_from_prediction(
                img_rgb,
                contrast_hwc,
                res["pred_mask"],
                image_id=spec.image_id,
                model_name="unet",
                config=analysis_cfg,
                prob_map=res["prob_map"],
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(float(res["latency_ms"]))
            all_flakes.extend(frame_flakes)

            recovered = _recover_target_flake_masks(
                frame_flakes,
                res["pred_mask"],
                target_layers=target_layer_set,
                pred_instances=None,
            )
            target_masks.update(recovered)
            if sys.stderr.isatty():
                pbar.set_postfix_str(f"flakes={len(all_flakes)} last={total_ms:.0f}ms")

        runtime_info: dict[str, Any] = {
            "checkpoint": _to_rel_posix(ckpt_path, project_root),
            "checkpoint_epoch": int(ckpt_meta.get("epoch", 0)),
            "device": str(device),
            "device_name": device_name,
            "amp_enabled": bool(use_amp),
            "patch_size": patch_size,
            "eval_stride": eval_stride,
            "eval_batch_size": eval_batch_size,
            "min_area_px": min_area_px,
        }
        return all_flakes, target_masks, latencies_ms, runtime_info

    # Contrast-GMM physics baseline
    from graphene_pipeline.models.contrast_gmm import ContrastGMMDetector

    default_ckpt = project_root / "outputs" / "checkpoints" / "contrast_gmm.joblib"
    ckpt_path = (
        _resolve_repo_path(args.checkpoint, project_root)
        if args.checkpoint is not None
        else default_ckpt
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Contrast-GMM checkpoint not found at {ckpt_path}. "
            "Provide a valid path via `--checkpoint`."
        )

    detector = ContrastGMMDetector.load(ckpt_path)
    gmm_flat_field = bool(detector.config.apply_flat_field)
    gmm_sigma = float(detector.config.flat_field_sigma)

    print(
        f"[Model] Loaded ContrastGMMDetector from {_to_rel_posix(ckpt_path, project_root)} "
        f"(tau={detector.config.mahalanobis_threshold:.2f}, "
        f"p_fg>={detector.config.fp_prob_threshold:.2f}, device=CPU)"
    )

    pbar = tqdm(
        frames,
        desc="Infer Contrast-GMM",
        unit="img",
        ascii=True,
        ncols=100,
        disable=not sys.stderr.isatty(),
    )
    for spec in pbar:
        img_rgb = _load_rgb_image(spec.image_path)
        res = detector.predict(img_rgb)
        contrast_hwc = image_to_contrast(
            img_rgb,
            apply_flat_field=gmm_flat_field,
            flat_field_sigma=gmm_sigma,
            contrast_clip=contrast_clip,
        )
        frame_flakes = extract_flakes_from_prediction(
            img_rgb,
            contrast_hwc,
            res["pred_mask"],
            image_id=spec.image_id,
            model_name="contrast_gmm",
            config=analysis_cfg,
            pred_instances=res["pred_instances"],
        )
        latencies_ms.append(float(res["latency_ms"]))
        all_flakes.extend(frame_flakes)

        recovered = _recover_target_flake_masks(
            frame_flakes,
            res["pred_mask"],
            target_layers=target_layer_set,
            pred_instances=res["pred_instances"],
        )
        target_masks.update(recovered)
        if sys.stderr.isatty():
            pbar.set_postfix_str(
                f"flakes={len(all_flakes)} last={float(res['latency_ms']):.0f}ms"
            )

    runtime_info = {
        "checkpoint": _to_rel_posix(ckpt_path, project_root),
        "device": "cpu",
        "device_name": "CPU",
        "mahalanobis_threshold": float(detector.config.mahalanobis_threshold),
        "fp_prob_threshold": float(detector.config.fp_prob_threshold),
        "min_area_px": int(detector.config.min_area_px),
    }
    return all_flakes, target_masks, latencies_ms, runtime_info


# ---------------------------------------------------------------------------
# Terminal Candidate Summary Table
# ---------------------------------------------------------------------------


def print_candidate_table(
    candidates: Sequence[FlakeRecord],
    *,
    gt_verification: Mapping[str, Any] | None = None,
) -> None:
    """Print a crisp aligned terminal table of Top-K Raman/AFM candidates."""
    if not candidates:
        print("\n[Shortlist] No flakes met the Top-K Raman/AFM filtering criteria.")
        return

    gt_by_id: dict[str, Mapping[str, Any]] = {}
    if gt_verification is not None:
        for row in gt_verification.get("per_candidate", []):
            gt_by_id[str(row["flake_id"])] = row

    has_gt = bool(gt_by_id)
    header = (
        f"  {'Rank':>4} | {'Image ID':<12} | {'Layer':<5} | {'Area (um^2)':>11} | "
        f"{'Clean':>5} | {'Conf':>5} | {'Sol':>5} | {'Score':>5} | "
        f"{'Centroid (x, y)':<17} | {'Recommended Check':<19}"
    )
    if has_gt:
        header += f" | {'GT Verification':<22}"
    sep = "  " + "-" * (len(header) - 2)

    print("\n=== Top-K Raman / AFM Verification Shortlist ===")
    print(header)
    print(sep)

    for idx, cand in enumerate(candidates, start=1):
        rank_num = int(cand.rank) if cand.rank is not None else idx
        short_id = (
            f"{cand.image_id[:10]}.." if len(cand.image_id) > 12 else cand.image_id
        )
        layer_str = _short_layer_tag(cand.layer_label, cand.class_id)
        cent_str = f"({cand.centroid_x_px:6.1f}, {cand.centroid_y_px:6.1f})"
        line = (
            f"  #{rank_num:>3d} | {short_id:<12} | {layer_str:<5} | "
            f"{cand.area_um2:>11.1f} | {cand.cleanliness_score:>5.2f} | "
            f"{cand.confidence:>5.2f} | {cand.solidity:>5.2f} | "
            f"{cand.raman_priority_score:>5.3f} | {cent_str:<17} | "
            f"{cand.recommended_check:<19}"
        )
        if has_gt:
            gt_row = gt_by_id.get(cand.flake_id)
            if gt_row is None or not gt_row.get("gt_available", False):
                gt_badge = "N/A"
            elif gt_row["verified_exact"]:
                gt_badge = f"GT OK (IoU {gt_row['gt_same_class_iou']:.2f})"
            elif gt_row["verified_any_fg"]:
                gt_lbl = _short_layer_tag(
                    str(gt_row["gt_dominant_class_label"]),
                    int(gt_row["gt_dominant_class_id"]),
                )
                gt_badge = f"FG {gt_lbl} (IoU {gt_row['gt_any_fg_iou']:.2f})"
            elif gt_row.get("status") == "duplicate_gt_match":
                gt_badge = f"DUP (IoU {gt_row['gt_any_fg_iou']:.2f})"
            else:
                gt_badge = f"FP (IoU {gt_row['gt_any_fg_iou']:.2f})"
            line += f" | {gt_badge:<22}"
        print(line)


# ---------------------------------------------------------------------------
# Publication-Ready Figure 08: Raman/AFM Candidate Contact Sheet
# ---------------------------------------------------------------------------


def _choose_scale_bar_um(crop_w_px: int, pixel_size_um: float) -> int:
    """Pick a clean physical scale bar length (~18-32% of crop width)."""
    fov_w_um = crop_w_px * pixel_size_um
    for candidate in (100, 50, 25, 20, 15, 10, 5, 2):
        if candidate <= 0.30 * fov_w_um:
            return candidate
    return 2


def _compute_square_crop(
    cand: FlakeRecord,
    img_h: int,
    img_w: int,
    *,
    pad_factor: float = 2.5,
    min_side_px: int = 180,
) -> tuple[int, int, int, int]:
    """Compute a tight square crop centered on the flake, cleanly clipped to frame."""
    bbox_h = max(1, cand.bbox_r1 - cand.bbox_r0)
    bbox_w = max(1, cand.bbox_c1 - cand.bbox_c0)
    span = max(bbox_h, bbox_w)
    side = max(min_side_px, int(round(pad_factor * span)))
    side = min(side, img_h, img_w)

    r0 = int(round(cand.centroid_y_px - side / 2.0))
    c0 = int(round(cand.centroid_x_px - side / 2.0))
    r0 = max(0, min(r0, img_h - side))
    c0 = max(0, min(c0, img_w - side))
    return r0, r0 + side, c0, c0 + side


def _draw_top_left_scale_bar(
    ax: plt.Axes,
    crop_h: int,
    crop_w: int,
    pixel_size_um: float,
) -> None:
    """Draw a calibrated physical scale bar cleanly in the top-left corner."""
    bar_um = _choose_scale_bar_um(crop_w, pixel_size_um)
    bar_px = bar_um / pixel_size_um
    x0 = crop_w * 0.045
    x1 = x0 + bar_px
    y_bar = crop_h * 0.065

    # Semi-transparent dark backing pill behind bar + label for crisp legibility
    ax.plot(
        [x0, x1],
        [y_bar, y_bar],
        color="#0F172A",
        linewidth=4.6,
        solid_capstyle="butt",
        zorder=11,
    )
    ax.plot(
        [x0, x1],
        [y_bar, y_bar],
        color="white",
        linewidth=2.3,
        solid_capstyle="butt",
        zorder=12,
    )
    ax.text(
        0.5 * (x0 + x1),
        y_bar + crop_h * 0.032,
        f"{bar_um} \u00b5m",
        color="white",
        fontsize=7.8,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=13,
        bbox=dict(
            boxstyle="round,pad=0.16",
            facecolor=(0.05, 0.09, 0.16, 0.78),
            edgecolor="none",
        ),
    )


def _draw_raman_crosshair(
    ax: plt.Axes,
    cx_local: float,
    cy_local: float,
    crop_side: int,
) -> None:
    """Draw a precision microscope Raman laser targeting reticle at flake centroid."""
    gap = max(3.0, 0.020 * crop_side)
    arm = max(10.0, 0.072 * crop_side)
    ring_r = max(5.0, 0.034 * crop_side)

    segments = [
        ([cx_local - arm, cx_local - gap], [cy_local, cy_local]),
        ([cx_local + gap, cx_local + arm], [cy_local, cy_local]),
        ([cx_local, cx_local], [cy_local - arm, cy_local - gap]),
        ([cx_local, cx_local], [cy_local + gap, cy_local + arm]),
    ]
    for xs, ys in segments:
        ax.plot(xs, ys, color="#0F172A", linewidth=2.6, solid_capstyle="round", zorder=9)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=1.25, solid_capstyle="round", zorder=10)

    ring_outer = mpatches.Circle(
        (cx_local, cy_local),
        radius=ring_r,
        facecolor="none",
        edgecolor="#0F172A",
        linewidth=2.2,
        alpha=0.85,
        zorder=9,
    )
    ring_inner = mpatches.Circle(
        (cx_local, cy_local),
        radius=ring_r,
        facecolor="none",
        edgecolor="#FFFFFF",
        linewidth=1.1,
        alpha=0.98,
        zorder=10,
    )
    ax.add_patch(ring_outer)
    ax.add_patch(ring_inner)


def render_raman_contact_sheet(
    all_flakes: Sequence[FlakeRecord],
    candidates: Sequence[FlakeRecord],
    flake_masks: Mapping[str, np.ndarray],
    image_paths: Mapping[str, Path],
    *,
    analysis_cfg: AnalysisConfig,
    effective_min_area_um2: float,
    model_name: str,
    source_desc: str,
    num_images: int,
    output_path: Path,
    project_root: Path,
    gt_verification: Mapping[str, Any] | None = None,
) -> Path:
    """Render publication-ready 3-row Raman/AFM Candidate Contact Sheet (Figure 08)."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "font.size": 9.6,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "savefig.facecolor": "white",
        }
    )

    gt_by_id: dict[str, Mapping[str, Any]] = {}
    if gt_verification is not None:
        for row in gt_verification.get("per_candidate", []):
            gt_by_id[str(row["flake_id"])] = row

    fig = plt.figure(figsize=(15.8, 13.5), dpi=200)
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.92, 1.0],
        hspace=0.25,
        left=0.062,
        right=0.975,
        top=0.905,
        bottom=0.058,
    )

    # ------------------------------------------------------------------
    # Rows 1-2: 2x3 Grid of Top-6 Ranked Raman/AFM Candidates
    # ------------------------------------------------------------------
    gs_top = gridspec.GridSpecFromSubplotSpec(
        2,
        3,
        subplot_spec=outer[0],
        hspace=0.21,
        wspace=0.06,
    )

    top_six = list(candidates[:6])
    rgb_cache: dict[str, np.ndarray] = {}

    for slot in range(6):
        ax = fig.add_subplot(gs_top[slot // 3, slot % 3])
        if slot >= len(top_six):
            ax.axis("off")
            continue

        cand = top_six[slot]
        rank_num = int(cand.rank) if cand.rank is not None else slot + 1
        if cand.image_id not in rgb_cache:
            rgb_cache[cand.image_id] = _load_rgb_image(image_paths[cand.image_id])
        img_rgb = rgb_cache[cand.image_id]
        img_h, img_w = img_rgb.shape[:2]

        cr0, cr1, cc0, cc1 = _compute_square_crop(
            cand, img_h, img_w, pad_factor=2.5, min_side_px=180
        )
        rgb_crop = img_rgb[cr0:cr1, cc0:cc1]
        crop_h, crop_w = rgb_crop.shape[:2]

        ax.imshow(rgb_crop)
        ax.set_xlim(-0.5, crop_w - 0.5)
        ax.set_ylim(crop_h - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

        layer_col = LAYER_COLORS.get(cand.class_id, "#E63946")
        for spine in ax.spines.values():
            spine.set_edgecolor("#475569")
            spine.set_linewidth(1.1)

        # Exact subtle segmentation contour outline in layer color
        mask_crop = flake_masks.get(cand.flake_id)
        if mask_crop is not None:
            local_mask = np.zeros((crop_h, crop_w), dtype=bool)
            ov_r0 = max(cand.bbox_r0, cr0)
            ov_c0 = max(cand.bbox_c0, cc0)
            ov_r1 = min(cand.bbox_r1, cr1)
            ov_c1 = min(cand.bbox_c1, cc1)
            if ov_r0 < ov_r1 and ov_c0 < ov_c1:
                local_mask[
                    ov_r0 - cr0 : ov_r1 - cr0,
                    ov_c0 - cc0 : ov_c1 - cc0,
                ] = mask_crop[
                    ov_r0 - cand.bbox_r0 : ov_r1 - cand.bbox_r0,
                    ov_c0 - cand.bbox_c0 : ov_c1 - cand.bbox_c0,
                ]
            if np.any(local_mask):
                padded = np.pad(local_mask.astype(np.float32), 1, mode="constant", constant_values=0.0)
                for contour in find_contours(padded, 0.5):
                    cy_pts = contour[:, 0] - 1.0
                    cx_pts = contour[:, 1] - 1.0
                    ax.plot(
                        cx_pts,
                        cy_pts,
                        color="#0F172A",
                        linewidth=2.2,
                        alpha=0.40,
                        zorder=6,
                    )
                    ax.plot(
                        cx_pts,
                        cy_pts,
                        color=layer_col,
                        linewidth=1.45,
                        alpha=0.96,
                        zorder=7,
                    )

        # Precision Raman laser targeting crosshair at centroid
        cx_local = cand.centroid_x_px - cc0
        cy_local = cand.centroid_y_px - cr0
        _draw_raman_crosshair(ax, cx_local, cy_local, min(crop_h, crop_w))

        # Calibrated scale bar in top-left corner
        _draw_top_left_scale_bar(ax, crop_h, crop_w, analysis_cfg.pixel_size_um)

        # Optional GT verification badge in top-right corner
        gt_row = gt_by_id.get(cand.flake_id)
        if gt_row is not None and gt_row.get("gt_available", False):
            if gt_row["verified_exact"]:
                gt_text = f"GT \u2713 {gt_row['gt_same_class_iou']:.2f}"
                gt_bg = (0.06, 0.45, 0.24, 0.90)
                gt_edge = "#86EFAC"
            elif gt_row["verified_any_fg"]:
                gt_lbl = _short_layer_tag(
                    str(gt_row["gt_dominant_class_label"]),
                    int(gt_row["gt_dominant_class_id"]),
                )
                gt_text = f"FG {gt_lbl} {gt_row['gt_any_fg_iou']:.2f}"
                gt_bg = (0.72, 0.40, 0.04, 0.90)
                gt_edge = "#FDE68A"
            elif gt_row.get("status") == "duplicate_gt_match":
                gt_text = f"DUP {gt_row['gt_any_fg_iou']:.2f}"
                gt_bg = (0.58, 0.28, 0.08, 0.90)
                gt_edge = "#FDBA74"
            else:
                gt_text = f"FP {gt_row['gt_any_fg_iou']:.2f}"
                gt_bg = (0.65, 0.11, 0.14, 0.90)
                gt_edge = "#FCA5A5"

            ax.text(
                0.965,
                0.960,
                gt_text,
                transform=ax.transAxes,
                color="white",
                fontsize=7.9,
                fontweight="bold",
                ha="right",
                va="top",
                zorder=14,
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    facecolor=gt_bg,
                    edgecolor=gt_edge,
                    linewidth=0.9,
                ),
            )

        # Clean header title above crop
        layer_short = _short_layer_tag(cand.layer_label, cand.class_id)
        ax.set_title(
            f"#{rank_num} | {layer_short} | {cand.area_um2:.0f} \u00b5m\u00b2 | "
            f"Clean {cand.cleanliness_score:.2f}",
            fontsize=10.1,
            fontweight="bold",
            color="#0F172A",
            pad=6,
        )

        # Subtle dark pill badge centered at bottom
        ax.text(
            0.50,
            0.032,
            f"Conf {cand.confidence:.2f} | Sol {cand.solidity:.2f} | "
            f"Score {cand.raman_priority_score:.2f}",
            transform=ax.transAxes,
            color="white",
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=14,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=(0.05, 0.09, 0.16, 0.84),
                edgecolor=(1.0, 1.0, 1.0, 0.25),
                linewidth=0.65,
            ),
        )

    # ------------------------------------------------------------------
    # Row 3: Two Side-by-Side Summary Panels
    # ------------------------------------------------------------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[1],
        width_ratios=[1.05, 1.0],
        wspace=0.30,
    )

    # Bottom-Left: Flake Quality Landscape (log10 Area vs. Cleanliness Score)
    ax_land = fig.add_subplot(gs_bot[0, 0])
    ax_land.set_axisbelow(True)
    ax_land.grid(True, which="major", linestyle="-", color="#E2E8F0", alpha=0.9, zorder=0)

    top_k_ids = {c.flake_id for c in candidates}
    areas_all = [max(f.area_um2, 1.0) for f in all_flakes]
    lo_refs = list(areas_all) if areas_all else [25.0]
    hi_refs = list(areas_all) if areas_all else [1000.0]
    if effective_min_area_um2 > 0.0:
        lo_refs.append(effective_min_area_um2 * 0.45)
        hi_refs.append(effective_min_area_um2 * 12.0)
    x_min_val = min(lo_refs)
    x_max_val = max(hi_refs)
    x_lo = max(10.0, x_min_val * 0.78)
    x_hi = max(x_lo * 2.0, x_max_val * 1.45)

    if effective_min_area_um2 > 0.0:
        if effective_min_area_um2 > x_lo:
            ax_land.axvspan(
                x_lo, effective_min_area_um2, color="#F1F5F9", alpha=0.85, zorder=1
            )
        ax_land.axvline(
            effective_min_area_um2,
            color="#475569",
            linestyle="--",
            linewidth=1.35,
            zorder=2,
        )

    present_layers = sorted({f.class_id for f in all_flakes})
    for cid in present_layers:
        layer_flakes = [
            f for f in all_flakes if f.class_id == cid and f.flake_id not in top_k_ids
        ]
        if not layer_flakes:
            continue
        ax_land.scatter(
            [f.area_um2 for f in layer_flakes],
            [f.cleanliness_score for f in layer_flakes],
            s=34,
            color=LAYER_COLORS.get(cid, "#64748B"),
            edgecolors="#1E293B",
            linewidths=0.45,
            alpha=0.68,
            zorder=4,
            label=LAYER_SHORT_LABELS.get(cid, f"{cid}L"),
        )

    if candidates:
        ax_land.scatter(
            [c.area_um2 for c in candidates],
            [c.cleanliness_score for c in candidates],
            marker="*",
            s=205,
            color="#FACC15",
            edgecolors="#B91C1C",
            linewidths=1.05,
            zorder=8,
            label=f"Top-{len(candidates)} Raman Shortlist",
        )

        # Annotate top-6 stars with collision-avoided rank callouts (avoiding both labels & stars)
        star_coords_log: list[tuple[float, float]] = [
            (math.log10(max(c.area_um2, 1.0)), c.cleanliness_score) for c in candidates
        ]
        placed_log: list[tuple[float, float]] = []
        y_vals_all = [f.cleanliness_score for f in all_flakes]
        y_min_est = max(0.0, math.floor(min([0.20, *(y_vals_all or [0.4])]) * 10.0) / 10.0 - 0.05)
        y_span_est = max(0.35, 1.06 - y_min_est)
        log_lo = math.log10(x_lo)
        log_hi = math.log10(x_hi)
        log_span = max(0.5, log_hi - log_lo)
        offsets = [
            (0.036, 0.065),
            (-0.048, 0.065),
            (0.042, -0.075),
            (-0.055, -0.075),
            (0.072, 0.035),
            (-0.078, 0.035),
            (0.072, -0.040),
            (-0.078, -0.040),
            (0.0, 0.115),
            (0.0, -0.115),
            (0.105, 0.080),
            (-0.105, 0.080),
            (0.105, -0.085),
            (-0.105, -0.085),
        ]
        for cand in top_six:
            rank_num = int(cand.rank) if cand.rank is not None else 0
            lx = math.log10(max(cand.area_um2, 1.0))
            ly = cand.cleanliness_score
            best_pos = (
                float(np.clip(lx + 0.04 * log_span, log_lo + 0.04 * log_span, log_hi - 0.04 * log_span)),
                float(np.clip(ly + 0.07 * y_span_est, y_min_est + 0.07 * y_span_est, 1.015)),
            )
            best_penalty = float("inf")
            for ox, oy in offsets:
                tx = float(np.clip(lx + ox * log_span, log_lo + 0.045 * log_span, log_hi - 0.045 * log_span))
                ty = float(np.clip(ly + oy * y_span_est, y_min_est + 0.07 * y_span_est, 1.015))
                lbl_hit = sum(
                    1
                    for px, py in placed_log
                    if abs(tx - px) < 0.072 * log_span and abs(ty - py) < 0.078 * y_span_est
                )
                star_hit = sum(
                    1
                    for sx, sy in star_coords_log
                    if abs(tx - sx) < 0.052 * log_span and abs(ty - sy) < 0.062 * y_span_est
                )
                # Prefer close, zero-collision positions
                dist_norm = math.hypot((tx - lx) / log_span, (ty - ly) / y_span_est)
                penalty = 100.0 * lbl_hit + 25.0 * star_hit + dist_norm
                if penalty < best_penalty:
                    best_penalty = penalty
                    best_pos = (tx, ty)
                if lbl_hit == 0 and star_hit == 0:
                    break
            placed_log.append(best_pos)
            ax_land.annotate(
                f"#{rank_num}",
                xy=(cand.area_um2, ly),
                xytext=(10.0 ** best_pos[0], best_pos[1]),
                fontsize=7.8,
                fontweight="bold",
                color="#991B1B",
                ha="center",
                va="center",
                zorder=9,
                arrowprops=dict(arrowstyle="-", color="#991B1B", lw=0.80, alpha=0.80),
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor="#FEF9C3",
                    edgecolor="#B91C1C",
                    linewidth=0.68,
                    alpha=0.94,
                ),
            )

    ax_land.set_xscale("log")
    ax_land.set_xlim(x_lo, x_hi)
    candidate_ticks = [20, 30, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    visible_ticks = [t for t in candidate_ticks if x_lo * 0.98 <= t <= x_hi * 1.02]
    if visible_ticks:
        ax_land.set_xticks(visible_ticks)
    ax_land.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax_land.xaxis.set_minor_formatter(NullFormatter())

    y_min_clean = min([0.20, *(f.cleanliness_score for f in all_flakes)])
    y_bot = max(0.0, math.floor(y_min_clean * 10.0) / 10.0 - 0.05)
    ax_land.set_ylim(y_bot, 1.06)

    # Cutoff label cleanly anchored at bottom right of vertical dashed line
    if effective_min_area_um2 > 0.0:
        ax_land.text(
            effective_min_area_um2 * 1.06,
            y_bot + 0.035 * (1.06 - y_bot),
            f"{effective_min_area_um2:.0f} \u00b5m\u00b2\nusability cutoff",
            fontsize=8.1,
            fontweight="bold",
            color="#334155",
            ha="left",
            va="bottom",
            zorder=7,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor=(1.0, 1.0, 1.0, 0.88),
                edgecolor="#CBD5E1",
                linewidth=0.7,
            ),
        )

    ax_land.set_xlabel(
        r"Flake Area ($\mu\mathrm{m}^2$, $\log_{10}$ scale)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_land.set_ylabel("Interior Cleanliness Score (0 \u2013 1)", fontsize=10.0, fontweight="bold")
    ax_land.set_title(
        f"Flake Quality Landscape (N = {len(all_flakes):,} Cataloged Flakes)",
        fontsize=10.8,
        fontweight="bold",
        pad=26,
        color="#0F172A",
    )
    ax_land.spines["top"].set_visible(False)
    ax_land.spines["right"].set_visible(False)

    # Clean legend placed above the plot area so it never obscures scatter points
    legend_handles: list[Any] = []
    for cid in (1, 2, 3, 4):
        if cid in present_layers:
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    color="none",
                    marker="o",
                    markersize=6.2,
                    markerfacecolor=LAYER_COLORS[cid],
                    markeredgecolor="#1E293B",
                    markeredgewidth=0.5,
                    label=f"{cid}L",
                )
            )
    if candidates:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color="none",
                marker="*",
                markersize=10.0,
                markerfacecolor="#FACC15",
                markeredgecolor="#B91C1C",
                markeredgewidth=0.9,
                label=f"Top-{len(candidates)} Shortlist",
            )
        )
    if legend_handles:
        ax_land.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=len(legend_handles),
            fontsize=8.3,
            columnspacing=0.9,
            handletextpad=0.35,
        )

    # ------------------------------------------------------------------
    # Bottom-Right: Top-K Raman Candidate Score Breakdown (Stacked Bars)
    # ------------------------------------------------------------------
    ax_bar = fig.add_subplot(gs_bot[0, 1])
    ax_bar.set_axisbelow(True)
    ax_bar.xaxis.grid(True, linestyle="-", color="#E2E8F0", alpha=0.9, zorder=0)
    ax_bar.yaxis.grid(False)

    w_sum = (
        analysis_cfg.weight_confidence
        + analysis_cfg.weight_cleanliness
        + analysis_cfg.weight_area
        + analysis_cfg.weight_shape
    )
    w_conf = analysis_cfg.weight_confidence / w_sum
    w_clean = analysis_cfg.weight_cleanliness / w_sum
    w_area = analysis_cfg.weight_area / w_sum
    w_shape = analysis_cfg.weight_shape / w_sum

    if candidates:
        n_c = len(candidates)
        y_pos = np.arange(n_c, dtype=np.float64)
        conf_contrib = np.array([w_conf * c.confidence for c in candidates], dtype=np.float64)
        clean_contrib = np.array(
            [w_clean * c.cleanliness_score for c in candidates], dtype=np.float64
        )
        area_contrib = np.array([w_area * c.area_score for c in candidates], dtype=np.float64)
        shape_contrib = np.array([w_shape * c.shape_score for c in candidates], dtype=np.float64)
        totals = np.array([c.raman_priority_score for c in candidates], dtype=np.float64)

        bar_h = min(0.68, max(0.45, 5.8 / max(n_c, 6)))
        left_acc = np.zeros(n_c, dtype=np.float64)
        components = [
            (f"Conf ({w_conf:.2f})", SCORE_COMPONENT_COLORS["confidence"], conf_contrib),
            (f"Clean ({w_clean:.2f})", SCORE_COMPONENT_COLORS["cleanliness"], clean_contrib),
            (f"Area ({w_area:.2f})", SCORE_COMPONENT_COLORS["area"], area_contrib),
            (f"Shape ({w_shape:.2f})", SCORE_COMPONENT_COLORS["shape"], shape_contrib),
        ]
        for label_txt, color_hex, vals in components:
            ax_bar.barh(
                y_pos,
                vals,
                left=left_acc,
                height=bar_h,
                color=color_hex,
                edgecolor="#1E293B",
                linewidth=0.55,
                label=label_txt,
                zorder=3,
            )
            left_acc = left_acc + vals

        y_labels: list[str] = []
        for idx, cand in enumerate(candidates):
            rank_num = int(cand.rank) if cand.rank is not None else idx + 1
            l_tag = _short_layer_tag(cand.layer_label, cand.class_id)
            gt_row = gt_by_id.get(cand.flake_id)
            if gt_row is not None and gt_row.get("gt_available", False):
                if gt_row["verified_exact"]:
                    gt_sym = " [\u2713]"
                elif gt_row["verified_any_fg"]:
                    gt_sym = " [~]"
                else:
                    gt_sym = " [\u00d7]"
            else:
                gt_sym = ""
            y_labels.append(f"#{rank_num} {l_tag} ({cand.area_um2:.0f} \u00b5m\u00b2){gt_sym}")

            ax_bar.text(
                float(totals[idx]) + 0.015,
                y_pos[idx],
                f"{totals[idx]:.3f}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold",
                color="#0F172A",
                zorder=5,
            )

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(y_labels, fontsize=8.5, fontweight="bold")
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0.0, 1.12)
        ax_bar.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_bar.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4,
            fontsize=8.1,
            columnspacing=0.75,
            handlelength=1.2,
            handletextpad=0.35,
        )
    else:
        ax_bar.text(
            0.5,
            0.5,
            "No qualifying Top-K candidates",
            transform=ax_bar.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#64748B",
        )
        ax_bar.set_xlim(0.0, 1.0)
        ax_bar.set_yticks([])

    ax_bar.set_xlabel("Weighted Raman Priority Score (0 \u2013 1)", fontsize=10.0, fontweight="bold")
    ax_bar.set_title(
        f"Top-{len(candidates)} Raman Priority Score Breakdown",
        fontsize=10.8,
        fontweight="bold",
        pad=26,
        color="#0F172A",
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Figure-Level Title & Subtitle
    # ------------------------------------------------------------------
    model_title = "PyTorch U-Net" if model_name == "unet" else "Contrast-GMM"
    target_str = ", ".join(f"{c}L" for c in analysis_cfg.target_layers)
    title_main = (
        f"Automated Top-K Raman / AFM Verification Shortlist — {model_title} "
        f"({source_desc}, N = {num_images:,} Frames)"
    )

    subtitle_parts = [
        f"Target: {target_str}",
        f"Cataloged Flakes: {len(all_flakes):,}",
        f"Top-{len(candidates)} Ranked (Area \u2265 {effective_min_area_um2:.0f} \u00b5m\u00b2)",
    ]
    if gt_verification is not None and gt_verification.get("evaluated_candidates", 0) > 0:
        n_eval = int(gt_verification["evaluated_candidates"])
        n_exact = int(gt_verification["exact_matches"])
        n_fg = int(gt_verification["any_fg_matches"])
        p_at_k = 100.0 * float(gt_verification["precision_at_k"])
        fg_p_at_k = 100.0 * float(gt_verification["any_fg_precision_at_k"])
        subtitle_parts.append(
            f"GT Exact Precision@{n_eval}: {n_exact}/{n_eval} ({p_at_k:.0f}%)"
        )
        subtitle_parts.append(
            f"Any-FG: {n_fg}/{n_eval} ({fg_p_at_k:.0f}%)"
        )

    fig.suptitle(
        title_main,
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.942,
        "  |  ".join(subtitle_parts),
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#334155",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved Raman contact sheet -> {_to_rel_posix(output_path, project_root)}")
    return output_path


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for end-to-end flake inference and Raman candidate ranking."""
    parser = argparse.ArgumentParser(
        description=(
            "Run end-to-end graphene flake segmentation, physical characterization, "
            "and Top-K Raman/AFM verification ranking."
        )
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
        default="unet",
        choices=["unet", "contrast_gmm"],
        help="Segmentation model to run (default: unet).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Optional checkpoint path override (defaults to outputs/checkpoints/unet_best.pt "
            "or outputs/checkpoints/contrast_gmm.joblib)."
        ),
    )

    src_group = parser.add_mutually_exclusive_group()
    src_group.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a single microscopy image (.jpg/.png) or directory of images.",
    )
    src_group.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        default=None,
        help="Official dataset split from splits.json (default: 'test' when --input is omitted).",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images processed.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for PyTorch U-Net: 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--target-layers",
        nargs="+",
        type=int,
        default=None,
        help="Target graphene layer class IDs for Raman ranking (default from config: [1]).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of Top-K Raman/AFM candidates to shortlist (default from config: 10).",
    )
    parser.add_argument(
        "--min-area-um2",
        type=float,
        default=None,
        help="Optional override for minimum candidate area in um^2.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Optional override for minimum model confidence gate in [0, 1].",
    )
    parser.add_argument(
        "--include-border",
        action="store_true",
        help="Include border-touching flakes in Raman ranking (sets exclude_border=False).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/catalogs",
        help="Output directory for flake catalog CSV and Top-K shortlist CSV/JSON (default: outputs/catalogs).",
    )
    parser.add_argument(
        "--figure-out",
        type=str,
        default="outputs/figures/08_top_k_raman_candidates.png",
        help="Output path for the Raman candidate contact sheet figure.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip rendering Figure 08 contact sheet.",
    )
    parser.add_argument(
        "--verify-gt",
        action="store_true",
        help=(
            "When running on --split val/test with GT semantic masks, cross-check Top-K "
            "candidates at exact IoU >= 0.50 (same class) and IoU >= 0.30 (any FG) and "
            "report empirical Precision@K."
        ),
    )

    args = parser.parse_args(argv)
    if args.input is None and args.split is None:
        args.split = "test"
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """CLI main entry point."""
    _configure_stdout()
    t_wall0 = time.perf_counter()
    args = parse_args(argv)

    config_path = _resolve_repo_path(args.config, PROJECT_ROOT)
    cfg = _load_config(config_path)
    analysis_cfg = AnalysisConfig.from_dict(cfg)

    effective_target_layers = (
        tuple(int(c) for c in args.target_layers)
        if args.target_layers is not None
        else analysis_cfg.target_layers
    )
    effective_top_k = (
        int(args.top_k) if args.top_k is not None else analysis_cfg.top_k_raman_candidates
    )
    effective_min_area = (
        float(args.min_area_um2)
        if args.min_area_um2 is not None
        else analysis_cfg.min_flake_area_um2
    )
    if not math.isfinite(effective_min_area) or effective_min_area < 0.0:
        raise ValueError(
            f"--min-area-um2 must be a finite number >= 0.0, got {effective_min_area!r}."
        )
    effective_min_conf = (
        float(args.min_confidence)
        if args.min_confidence is not None
        else analysis_cfg.min_confidence
    )
    effective_exclude_border = (
        False if args.include_border else analysis_cfg.exclude_border_flakes
    )

    # Validate target layers early before running potentially expensive inference
    analysis_cfg_for_run = AnalysisConfig(
        pixel_size_um=analysis_cfg.pixel_size_um,
        num_classes=analysis_cfg.num_classes,
        class_names=analysis_cfg.class_names,
        min_area_px=analysis_cfg.min_area_px,
        min_flake_area_um2=analysis_cfg.min_flake_area_um2,
        top_k_raman_candidates=effective_top_k,
        target_layers=effective_target_layers,
        min_confidence=effective_min_conf,
        exclude_border_flakes=effective_exclude_border,
        cleanliness_erosion_px=analysis_cfg.cleanliness_erosion_px,
        cleanliness_sigma_ref=analysis_cfg.cleanliness_sigma_ref,
        cleanliness_outlier_tol=analysis_cfg.cleanliness_outlier_tol,
        target_area_um2=analysis_cfg.target_area_um2,
        weight_confidence=analysis_cfg.weight_confidence,
        weight_cleanliness=analysis_cfg.weight_cleanliness,
        weight_area=analysis_cfg.weight_area,
        weight_shape=analysis_cfg.weight_shape,
    )

    frames, source_desc = collect_frames(args, cfg, PROJECT_ROOT)
    print(
        f"[Infer] Source={source_desc} | Images={len(frames)} | Model={args.model} | "
        f"Target layers={list(analysis_cfg_for_run.target_layers)} | Top-K={effective_top_k}"
    )

    all_flakes, target_masks, latencies_ms, runtime_info = run_model_inference(
        args,
        cfg,
        analysis_cfg_for_run,
        frames,
        target_layers=analysis_cfg_for_run.target_layers,
        project_root=PROJECT_ROOT,
    )

    candidates = rank_raman_candidates(
        all_flakes,
        config=analysis_cfg_for_run,
        top_k=effective_top_k,
        target_layers=analysis_cfg_for_run.target_layers,
        min_area_um2=effective_min_area,
        min_confidence=effective_min_conf,
        exclude_border=effective_exclude_border,
    )

    image_paths_by_id = {f.image_id: f.image_path for f in frames}
    mask_paths_by_id = {f.image_id: f.mask_path for f in frames}

    # Optional GT verification when running on splits with semantic masks
    gt_verification: dict[str, Any] | None = None
    if args.verify_gt:
        has_any_mask = any(f.mask_path is not None for f in frames)
        if not has_any_mask:
            print(
                "[Verify-GT] Skipping ground-truth verification: no GT semantic masks "
                "available for --input mode."
            )
        else:
            gt_verification = verify_candidates_against_gt(
                candidates,
                target_masks,
                mask_paths_by_id,
                num_classes=analysis_cfg_for_run.num_classes,
                class_names=analysis_cfg_for_run.class_names,
                target_layers=analysis_cfg_for_run.target_layers,
                same_class_iou_thresh=0.50,
                any_fg_iou_thresh=0.30,
            )

    # Flake counts per foreground layer
    flakes_by_layer: dict[str, int] = {
        analysis_cfg_for_run.class_names[cid]: 0
        for cid in range(1, analysis_cfg_for_run.num_classes)
    }
    for fl in all_flakes:
        lbl = analysis_cfg_for_run.class_names.get(fl.class_id, f"class_{fl.class_id}")
        flakes_by_layer[lbl] = flakes_by_layer.get(lbl, 0) + 1

    # Output paths
    output_dir = _resolve_repo_path(args.output_dir, PROJECT_ROOT)
    catalog_csv_path = output_dir / f"flake_catalog_{args.model}.csv"
    topk_csv_path = output_dir / f"top_k_raman_candidates_{args.model}.csv"
    topk_json_path = output_dir / f"top_k_raman_candidates_{args.model}.json"
    figure_out_path = _resolve_repo_path(args.figure_out, PROJECT_ROOT)

    rendered_fig_path: Path | None = None
    if not args.no_plot:
        rendered_fig_path = render_raman_contact_sheet(
            all_flakes,
            candidates,
            target_masks,
            image_paths_by_id,
            analysis_cfg=analysis_cfg_for_run,
            effective_min_area_um2=effective_min_area,
            model_name=args.model,
            source_desc=source_desc,
            num_images=len(frames),
            output_path=figure_out_path,
            project_root=PROJECT_ROOT,
            gt_verification=gt_verification,
        )

    wall_s = time.perf_counter() - t_wall0
    latency_summary = _summarize_latency(latencies_ms, wall_s)

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "source": source_desc,
        "split": args.split,
        "input_path": (
            _to_rel_posix(_resolve_existing_input_path(args.input, PROJECT_ROOT), PROJECT_ROOT)
            if args.input is not None
            else None
        ),
        "config_path": _to_rel_posix(config_path, PROJECT_ROOT),
        "runtime": runtime_info,
        "images_processed": len(frames),
        "max_images": args.max_images,
        "total_flakes_detected": len(all_flakes),
        "flakes_by_layer": flakes_by_layer,
        "top_k_requested": effective_top_k,
        "top_k_returned": len(candidates),
        "effective_filters": {
            "target_layers": [int(c) for c in analysis_cfg_for_run.target_layers],
            "min_area_um2": float(effective_min_area),
            "min_confidence": float(effective_min_conf),
            "exclude_border_flakes": bool(effective_exclude_border),
        },
        "analysis_config": analysis_cfg_for_run.to_dict(),
        "latency_ms": latency_summary,
        "figure_path": (
            _to_rel_posix(rendered_fig_path, PROJECT_ROOT)
            if rendered_fig_path is not None
            else None
        ),
        "gt_verification": gt_verification,
    }

    export_catalog_csv(all_flakes, catalog_csv_path)
    export_raman_shortlist(candidates, topk_csv_path, topk_json_path, metadata=metadata)

    # Crisp terminal reporting
    print_candidate_table(candidates, gt_verification=gt_verification)

    layer_summary_str = ", ".join(f"{k}: {v}" for k, v in flakes_by_layer.items())
    print(f"\n=== Inference & Catalog Summary ({args.model}) ===")
    print(
        f"  Images processed : {len(frames)} ({source_desc}) | "
        f"Mean latency: {latency_summary['mean']:.1f} ms/img "
        f"(wall: {latency_summary['total_wall_s']:.1f}s)"
    )
    print(f"  Total flakes     : {len(all_flakes):,} ({layer_summary_str})")
    print(f"  Top-K shortlisted: {len(candidates)} / {effective_top_k}")

    if gt_verification is not None:
        n_eval = int(gt_verification["evaluated_candidates"])
        n_exact = int(gt_verification["exact_matches"])
        n_fg = int(gt_verification["any_fg_matches"])
        p_at_k = 100.0 * float(gt_verification["precision_at_k"])
        fg_p_at_k = 100.0 * float(gt_verification["any_fg_precision_at_k"])
        layer_desc = (
            "Monolayer"
            if list(analysis_cfg_for_run.target_layers) == [1]
            else f"Target-Layer ({','.join(f'{c}L' for c in analysis_cfg_for_run.target_layers)})"
        )
        print(
            f"  [Verify-GT] Top-{n_eval} {layer_desc} Precision@{n_eval} "
            f"(same-class IoU >= 0.50): {n_exact}/{n_eval} ({p_at_k:.1f}%)"
        )
        print(
            f"  [Verify-GT] Top-{n_eval} Graphene Foreground Precision@{n_eval} "
            f"(any 1L-4L IoU >= 0.30) : {n_fg}/{n_eval} ({fg_p_at_k:.1f}%)"
        )

    print(f"  Catalog CSV      : {_to_rel_posix(catalog_csv_path, PROJECT_ROOT)}")
    print(f"  Shortlist CSV    : {_to_rel_posix(topk_csv_path, PROJECT_ROOT)}")
    print(f"  Shortlist JSON   : {_to_rel_posix(topk_json_path, PROJECT_ROOT)}")
    if rendered_fig_path is not None:
        print(f"  Contact Sheet    : {_to_rel_posix(rendered_fig_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
