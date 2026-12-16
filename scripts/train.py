"""CLI entry point for training the PyTorch GrapheneUNet segmentation model.

Engineered for reproducible, zero-leakage training on both Kaggle/Google Colab
free GPUs (CUDA AMP + optional RAM pre-caching) and local CPU smoke tests:

1. Loads deterministic stratified splits from ``data/metadata/splits.json``
   strictly using ``train_fit`` (340 images) and ``val`` (85 images) — zero access
   to the official held-out ``test`` split (1,362 images).
2. Trains :class:`graphene_pipeline.models.unet.GrapheneUNet` with
   foreground-aware class-balanced patch sampling (:class:`GraphenePatchDataset`),
   combined Focal + Foreground Soft Dice loss, ``AdamW``, ``CosineAnnealingLR``,
   gradient clipping, and PyTorch 2.x CUDA AMP (automatic FP32 fallback on CPU).
3. Validates full-resolution microscopy frames via smooth Hann-blended sliding
   windows (:func:`predict_full_image`), tracking pixel metrics
   (:class:`SegmentationConfusionMatrix`), flake-level metrics
   (:class:`FlakeDetectionEvaluator`), and full-chip validation loss.
4. Selects and persists the best checkpoint by **Validation Foreground Macro
   Pixel Dice** via :func:`save_unet_checkpoint`, supports early stopping, and
   exports strictly finite training history JSON to
   ``data/metadata/unet_train_history.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Mapping, Sequence
import warnings

if sys.platform == "win32":
    # Prevent Anaconda MKL + PyTorch duplicate OpenMP runtime aborts on Windows.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from graphene_pipeline.dataset import (  # noqa: E402
    GrapheneFullImageDataset,
    GraphenePatchDataset,
)
from graphene_pipeline.losses import (  # noqa: E402
    FocalDiceLoss,
    MultiClassFocalLoss,
    MultiClassSoftDiceLoss,
    build_loss_from_config,
)
from graphene_pipeline.metrics import (  # noqa: E402
    FlakeDetectionEvaluator,
    SegmentationConfusionMatrix,
)
from graphene_pipeline.models.unet import (  # noqa: E402
    GrapheneUNet,
    load_unet_checkpoint,
    predict_full_image,
    save_unet_checkpoint,
)


# ---------------------------------------------------------------------------
# I/O, Reproducibility & Device Utilities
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


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Path objects to strict finite JSON-serializable types."""
    if obj is None:
        return None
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
        if not math.isfinite(val):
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
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Expected YAML mapping in {config_path}, got {type(cfg).__name__}."
        )
    return cfg


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI ``--device`` string into a validated :class:`torch.device`."""
    requested = str(device_arg).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested --device {device_arg!r}, but CUDA is not available in this environment."
        )
    return device


def _device_display_name(device: torch.device) -> str:
    """Return a clean human-readable name for the active compute device."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    return "CPU"


# ---------------------------------------------------------------------------
# Zero-Leakage Splits Loading (train_fit & val ONLY)
# ---------------------------------------------------------------------------


def _load_train_val_splits(
    cfg: Mapping[str, Any],
    project_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    """Load ``train_fit`` and ``val`` records from ``splits.json`` with zero test access.

    Validates that ``train_fit``, ``val``, and ``test`` IDs are strictly pairwise
    disjoint, without ever opening or returning any ``test`` image or mask files.
    """
    metadata_dir = _resolve_repo_path(cfg["data"]["metadata_dir"], project_root)
    splits_path = metadata_dir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Deterministic splits file not found at {splits_path}. "
            "Ensure data/metadata/splits.json is present or generate it first via "
            "`python scripts/evaluate.py --model contrast_gmm --split val`."
        )

    with splits_path.open("r", encoding="utf-8") as f:
        splits_data = json.load(f)

    splits_dict = splits_data.get("splits")
    if not isinstance(splits_dict, Mapping):
        raise ValueError(f"Invalid splits file at {splits_path}: missing 'splits' mapping.")

    for split_name in ("train_fit", "val", "test"):
        if split_name not in splits_dict or not isinstance(splits_dict[split_name], list):
            raise ValueError(
                f"Invalid splits file at {splits_path}: missing list for split '{split_name}'."
            )

    train_records = list(splits_dict["train_fit"])
    val_records = list(splits_dict["val"])
    if not train_records or not val_records:
        raise ValueError(
            f"Invalid splits file at {splits_path}: train_fit and val must be non-empty."
        )

    train_ids = {str(r["id"]) for r in train_records}
    val_ids = {str(r["id"]) for r in val_records}
    test_ids = {str(r["id"]) for r in splits_dict["test"]}

    if len(train_ids) != len(train_records):
        raise ValueError("Duplicate sample IDs detected within 'train_fit'.")
    if len(val_ids) != len(val_records):
        raise ValueError("Duplicate sample IDs detected within 'val'.")
    if train_ids & val_ids:
        raise ValueError(
            f"Data leakage detected: {len(train_ids & val_ids)} IDs shared by train_fit and val."
        )
    if train_ids & test_ids:
        raise ValueError(
            f"Data leakage detected: {len(train_ids & test_ids)} IDs shared by train_fit and test."
        )
    if val_ids & test_ids:
        raise ValueError(
            f"Data leakage detected: {len(val_ids & test_ids)} IDs shared by val and test."
        )

    # Spot-check first and last files for train_fit and val only (never touch test files)
    for split_name, recs in (("train_fit", train_records), ("val", val_records)):
        for rec in (recs[0], recs[-1]):
            img_p = _resolve_repo_path(rec["image"], project_root)
            msk_p = _resolve_repo_path(rec["mask"], project_root)
            if not img_p.is_file() or not msk_p.is_file():
                raise FileNotFoundError(
                    f"Missing dataset file referenced by splits.json ({split_name}): "
                    f"image={img_p}, mask={msk_p}. "
                    "Run `python scripts/download_data.py` if raw data is not yet downloaded."
                )

    return train_records, val_records, splits_path


# ---------------------------------------------------------------------------
# Streaming Full-Image Validation Loss Helper
# ---------------------------------------------------------------------------


def _extract_loss_spec(criterion: nn.Module, num_classes: int) -> dict[str, Any]:
    """Extract scalar hyperparameters from configured loss module for full-chip val loss."""
    ignore_index = int(getattr(criterion, "ignore_index", -100))
    if isinstance(criterion, FocalDiceLoss):
        cw = (
            criterion.focal_loss.class_weights.detach().cpu().numpy().astype(np.float32)
            if criterion.focal_loss.class_weights is not None
            else None
        )
        return {
            "focal_weight": float(criterion.focal_weight),
            "dice_weight": float(criterion.dice_weight),
            "gamma": float(criterion.focal_loss.gamma),
            "class_weights": cw,
            "include_bg_dice": bool(criterion.dice_loss.include_background),
            "dice_smooth": float(criterion.dice_loss.smooth),
            "ignore_index": ignore_index,
            "num_classes": int(num_classes),
        }
    if isinstance(criterion, MultiClassFocalLoss):
        cw = (
            criterion.class_weights.detach().cpu().numpy().astype(np.float32)
            if criterion.class_weights is not None
            else None
        )
        return {
            "focal_weight": 1.0,
            "dice_weight": 0.0,
            "gamma": float(criterion.gamma),
            "class_weights": cw,
            "include_bg_dice": False,
            "dice_smooth": 1.0,
            "ignore_index": ignore_index,
            "num_classes": int(num_classes),
        }
    if isinstance(criterion, MultiClassSoftDiceLoss):
        return {
            "focal_weight": 0.0,
            "dice_weight": 1.0,
            "gamma": 0.0,
            "class_weights": None,
            "include_bg_dice": bool(criterion.include_background),
            "dice_smooth": float(criterion.smooth),
            "ignore_index": ignore_index,
            "num_classes": int(num_classes),
        }
    return {
        "focal_weight": 0.5,
        "dice_weight": 0.5,
        "gamma": 2.0,
        "class_weights": None,
        "include_bg_dice": False,
        "dice_smooth": 1.0,
        "ignore_index": ignore_index,
        "num_classes": int(num_classes),
    }


# ---------------------------------------------------------------------------
# Training & Validation Loops
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: GrapheneUNet,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    device: torch.device,
    amp_active: bool,
    grad_clip_norm: float,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run one epoch of mini-batch patch training and return mean finite train loss."""
    model.train()
    is_cuda = device.type == "cuda"
    running_loss = 0.0
    total_samples = 0
    non_finite_steps = 0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]",
        unit="batch",
        ascii=True,
        ncols=100,
    )
    for images, masks in pbar:
        images = images.to(device=device, non_blocking=is_cuda)
        masks = masks.to(device=device, non_blocking=is_cuda)
        batch_n = int(images.shape[0])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=amp_active):
            logits = model(images)
            loss = criterion(logits, masks)

        loss_val = float(loss.detach().item())
        if amp_active:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"Non-finite training loss ({loss_val!r}) encountered at epoch {epoch}."
                )
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        if math.isfinite(loss_val):
            running_loss += loss_val * batch_n
            total_samples += batch_n
            pbar.set_postfix(loss=f"{running_loss / total_samples:.4f}")
        else:
            non_finite_steps += 1

    if total_samples == 0:
        raise RuntimeError(
            f"All training batches produced non-finite loss at epoch {epoch} "
            f"(skipped={non_finite_steps})."
        )
    mean_loss = running_loss / float(total_samples)
    if not math.isfinite(mean_loss):
        raise RuntimeError(f"Epoch {epoch} average training loss is non-finite: {mean_loss!r}.")
    return float(mean_loss)


def validate_epoch(
    model: GrapheneUNet,
    val_dataset: GrapheneFullImageDataset,
    loss_spec: Mapping[str, Any],
    *,
    num_classes: int,
    class_names: dict[int, str],
    patch_size: int,
    eval_stride: int,
    eval_batch_size: int,
    min_area_px: int,
    device: torch.device,
    amp_active: bool,
    epoch: int,
    total_epochs: int,
) -> dict[str, Any]:
    """Run full-resolution sliding-window validation and compute pixel, flake & loss metrics."""
    model.eval()
    px_eval = SegmentationConfusionMatrix(num_classes=num_classes, class_names=class_names)
    fl_eval = FlakeDetectionEvaluator(
        num_classes=num_classes,
        iou_threshold=0.50,
        min_area_px=min_area_px,
        class_names=class_names,
    )

    focal_weight = float(loss_spec["focal_weight"])
    dice_weight = float(loss_spec["dice_weight"])
    gamma = float(loss_spec["gamma"])
    class_weights = loss_spec["class_weights"]
    include_bg_dice = bool(loss_spec["include_bg_dice"])
    dice_smooth = float(loss_spec["dice_smooth"])
    ignore_index = int(loss_spec.get("ignore_index", -100))
    start_c = 0 if include_bg_dice else 1

    focal_num = 0.0
    focal_den = 0.0
    dice_inter = np.zeros(num_classes, dtype=np.float64)
    dice_card = np.zeros(num_classes, dtype=np.float64)
    latencies_ms: list[float] = []

    pbar = tqdm(
        range(len(val_dataset)),
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ",
        unit="img",
        ascii=True,
        ncols=100,
    )
    for idx in pbar:
        contrast_hwc, gt_mask, _ = val_dataset.get_raw_pair(idx)
        res = predict_full_image(
            model,
            contrast_hwc,
            patch_size=patch_size,
            stride=eval_stride,
            batch_size=eval_batch_size,
            device=device,
            use_amp=amp_active,
            min_area_px=min_area_px,
        )
        pred_mask = res["pred_mask"]
        prob_map = res["prob_map"]
        latencies_ms.append(float(res["latency_ms"]))

        px_eval.update(pred_mask, gt_mask)
        fl_eval.update(pred_mask, gt_mask, prob_map=prob_map)

        # Accumulate exact dataset-level Focal + Soft Dice validation loss on blended probs
        valid_mask = gt_mask != ignore_index
        has_ignored = not bool(valid_mask.all())
        safe_gt = np.where(valid_mask, gt_mask, 0) if has_ignored else gt_mask

        if focal_weight > 0.0:
            pt = np.take_along_axis(prob_map, safe_gt[None, :, :], axis=0)[0]
            pt = np.clip(pt, 1e-7, 1.0)
            focal_factor = (1.0 - pt) ** gamma if gamma > 0.0 else 1.0
            if class_weights is not None:
                alpha_t = class_weights[safe_gt]
                if has_ignored:
                    alpha_t = alpha_t * valid_mask.astype(np.float32)
                focal_num += float(
                    np.sum(-alpha_t * focal_factor * np.log(pt), dtype=np.float64)
                )
                focal_den += float(np.sum(alpha_t, dtype=np.float64))
            else:
                if has_ignored:
                    valid_f = valid_mask.astype(np.float32)
                    focal_num += float(
                        np.sum(-valid_f * focal_factor * np.log(pt), dtype=np.float64)
                    )
                    focal_den += float(np.count_nonzero(valid_mask))
                else:
                    focal_num += float(
                        np.sum(-focal_factor * np.log(pt), dtype=np.float64)
                    )
                    focal_den += float(gt_mask.size)

        if dice_weight > 0.0:
            for c in range(start_c, num_classes):
                gt_c = (gt_mask == c) & valid_mask if has_ignored else (gt_mask == c)
                dice_inter[c] += float(prob_map[c][gt_c].sum(dtype=np.float64))
                pred_sum = (
                    float(prob_map[c][valid_mask].sum(dtype=np.float64))
                    if has_ignored
                    else float(prob_map[c].sum(dtype=np.float64))
                )
                dice_card[c] += pred_sum + float(np.count_nonzero(gt_c))

    pixel_metrics = px_eval.compute()
    flake_metrics = fl_eval.compute()

    val_loss = 0.0
    if focal_weight > 0.0:
        val_loss += focal_weight * (focal_num / max(focal_den, 1e-6))
    if dice_weight > 0.0:
        dice_per_class = (2.0 * dice_inter[start_c:] + dice_smooth) / (
            dice_card[start_c:] + dice_smooth
        )
        val_loss += dice_weight * (1.0 - float(np.mean(dice_per_class)))

    px_fg = pixel_metrics["foreground_macro"]
    fl_fg = flake_metrics["foreground_macro"]
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    return {
        "val_loss": float(val_loss),
        "val_fg_dice": float(px_fg["dice"]),
        "val_fg_iou": float(px_fg["iou"]),
        "val_fg_precision": float(px_fg["precision"]),
        "val_fg_recall": float(px_fg["recall"]),
        "val_flake_f1": float(fl_fg["f1"]),
        "val_flake_precision": float(fl_fg["precision"]),
        "val_flake_recall": float(fl_fg["recall"]),
        "val_flake_pr_auc": float(fl_fg["pr_auc"]),
        "val_latency_ms_mean": mean_lat,
        "per_class_pixel_dice": {
            str(c): float(pixel_metrics["per_class"][str(c)]["dice"])
            for c in range(1, num_classes)
        },
        "per_class_flake_f1": {
            str(c): float(flake_metrics["per_class"][str(c)]["f1"])
            for c in range(1, num_classes)
        },
    }


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for U-Net training."""
    parser = argparse.ArgumentParser(
        description=(
            "Train PyTorch GrapheneUNet with foreground-aware patch sampling, "
            "Focal+Dice loss, and sliding-window validation on deterministic splits."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML experiment config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for training.epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for training.batch_size.",
    )
    parser.add_argument(
        "--patches-per-epoch",
        type=int,
        default=None,
        help="Optional override for training.patches_per_epoch.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Optional override for training.learning_rate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto' (CUDA if available else CPU), 'cuda', or 'cpu'.",
    )
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument(
        "--amp",
        dest="amp",
        action="store_true",
        default=None,
        help="Enable CUDA Automatic Mixed Precision (active only when running on CUDA).",
    )
    amp_group.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        default=None,
        help="Disable Automatic Mixed Precision (force FP32 even on CUDA).",
    )
    parser.add_argument(
        "--cache-ram",
        action="store_true",
        default=False,
        help=(
            "Pre-cache training float16 optical contrast maps & masks in RAM "
            "(recommended on Kaggle/Colab GPUs for >5x faster epochs)."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=(
            "Optional override for DataLoader worker count (defaults safely to 0 on "
            "Windows unless explicitly specified, or training.num_workers on Linux)."
        ),
    )
    parser.add_argument(
        "--output-checkpoint",
        type=str,
        default="outputs/checkpoints/unet_best.pt",
        help="Output path for best validation checkpoint (default: outputs/checkpoints/unet_best.pt).",
    )
    parser.add_argument(
        "--history-out",
        type=str,
        default="data/metadata/unet_train_history.json",
        help="Output path for training history JSON (default: data/metadata/unet_train_history.json).",
    )
    parser.add_argument(
        "--max-train-images",
        type=int,
        default=None,
        help="Optional cap on train_fit images for fast local smoke checks.",
    )
    parser.add_argument(
        "--max-val-images",
        type=int,
        default=None,
        help="Optional cap on validation images for fast local smoke checks.",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=1,
        help="Run full sliding-window validation every N epochs and on the final epoch (default: 1).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume model weights and optimizer state.",
    )
    return parser.parse_args(argv)


def _validate_positive_override(value: int | None, flag_name: str) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{flag_name} must be strictly positive, got {value}.")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI main entry point for training GrapheneUNet."""
    _configure_stdout()
    args = parse_args(argv)

    _validate_positive_override(args.epochs, "--epochs")
    _validate_positive_override(args.batch_size, "--batch-size")
    _validate_positive_override(args.patches_per_epoch, "--patches-per-epoch")
    _validate_positive_override(args.max_train_images, "--max-train-images")
    _validate_positive_override(args.max_val_images, "--max-val-images")
    if args.val_every <= 0:
        raise ValueError(f"--val-every must be >= 1, got {args.val_every}.")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0.0):
        raise ValueError(f"--lr must be finite and strictly positive, got {args.lr}.")
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, got {args.num_workers}.")

    config_path = _resolve_repo_path(args.config, PROJECT_ROOT)
    cfg = _load_config(config_path)

    seed = int(cfg.get("seed", 42))
    _seed_everything(seed)

    device = _resolve_device(args.device)
    device_name = _device_display_name(device)

    data_cfg = cfg.get("data", {}) or {}
    prep_cfg = cfg.get("preprocessing", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    train_cfg = cfg.get("training", {}) or {}

    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 40))
    batch_size = int(
        args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 16)
    )
    patches_per_epoch = int(
        args.patches_per_epoch
        if args.patches_per_epoch is not None
        else train_cfg.get("patches_per_epoch", 2048)
    )
    lr = float(args.lr if args.lr is not None else train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 10))

    patch_size = int(data_cfg.get("patch_size", 256))
    num_classes = int(model_cfg.get("num_classes", 5))
    class_names = {int(k): str(v) for k, v in data_cfg.get("classes", {}).items()}
    apply_flat_field = bool(prep_cfg.get("flat_field_correction", False))
    flat_field_sigma = float(prep_cfg.get("flat_field_sigma", 50.0))

    contrast_clip_raw = train_cfg.get("contrast_clip", [-0.5, 1.0])
    contrast_clip = (float(contrast_clip_raw[0]), float(contrast_clip_raw[1]))
    foreground_crop_prob = float(train_cfg.get("foreground_crop_prob", 0.75))
    contrast_jitter_std = float(train_cfg.get("contrast_jitter_std", 0.015))
    bg_b_min_valid_raw = train_cfg.get("bg_b_min_valid", 70.0)
    bg_b_min_valid = float(bg_b_min_valid_raw) if bg_b_min_valid_raw is not None else None
    eval_stride = int(train_cfg.get("eval_stride", 192))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 16))
    min_area_px = int(train_cfg.get("min_area_px", 200))

    use_amp_requested = (
        bool(args.amp) if args.amp is not None else bool(train_cfg.get("use_amp", True))
    )
    amp_active = bool(use_amp_requested and device.type == "cuda")

    if args.num_workers is not None:
        num_workers = int(args.num_workers)
    elif sys.platform == "win32":
        num_workers = 0
    else:
        num_workers = int(train_cfg.get("num_workers", 2))

    output_checkpoint = _resolve_repo_path(args.output_checkpoint, PROJECT_ROOT)
    history_out = _resolve_repo_path(args.history_out, PROJECT_ROOT)

    # Load train_fit & val splits strictly (zero test split access)
    train_records_all, val_records_all, splits_path = _load_train_val_splits(cfg, PROJECT_ROOT)
    train_records = list(train_records_all)
    val_records = list(val_records_all)

    if args.max_train_images is not None:
        print(
            f"[Warning] --max-train-images={args.max_train_images} active: slicing train_fit "
            f"from {len(train_records)} to {min(len(train_records), args.max_train_images)} images."
        )
        train_records = train_records[: args.max_train_images]
    if args.max_val_images is not None:
        print(
            f"[Warning] --max-val-images={args.max_val_images} active: slicing val "
            f"from {len(val_records)} to {min(len(val_records), args.max_val_images)} images."
        )
        val_records = val_records[: args.max_val_images]

    train_img_paths = [_resolve_repo_path(r["image"], PROJECT_ROOT) for r in train_records]
    train_msk_paths = [_resolve_repo_path(r["mask"], PROJECT_ROOT) for r in train_records]
    val_img_paths = [_resolve_repo_path(r["image"], PROJECT_ROOT) for r in val_records]
    val_msk_paths = [_resolve_repo_path(r["mask"], PROJECT_ROOT) for r in val_records]
    val_ids = [str(r["id"]) for r in val_records]

    print(
        f"[Setup] Device: {device} ({device_name}) | AMP: {amp_active} | "
        f"Seed: {seed} | Workers: {num_workers} | Cache RAM: {bool(args.cache_ram)}"
    )
    print(
        f"[Splits] Zero-leakage splits loaded from {_to_rel_posix(splits_path, PROJECT_ROOT)} "
        f"(train_fit={len(train_records)}/{len(train_records_all)}, "
        f"val={len(val_records)}/{len(val_records_all)}, test=UNTOUCHED)"
    )

    t_ds0 = time.perf_counter()
    train_dataset = GraphenePatchDataset(
        train_img_paths,
        train_msk_paths,
        patch_size=patch_size,
        patches_per_epoch=patches_per_epoch,
        foreground_crop_prob=foreground_crop_prob,
        num_classes=num_classes,
        apply_flat_field=apply_flat_field,
        flat_field_sigma=flat_field_sigma,
        contrast_clip=contrast_clip,
        bg_b_min_valid=bg_b_min_valid,
        augment=True,
        contrast_jitter_std=contrast_jitter_std,
        cache_in_ram=bool(args.cache_ram),
        seed=seed,
    )
    val_dataset = GrapheneFullImageDataset(
        val_img_paths,
        val_msk_paths,
        image_ids=val_ids,
        apply_flat_field=apply_flat_field,
        flat_field_sigma=flat_field_sigma,
        contrast_clip=contrast_clip,
    )
    print(
        f"[Dataset] Indexed {train_dataset.num_images} valid train frames "
        f"(skipped_invalid_bg={train_dataset.skipped_invalid_bg}, "
        f"class_centers={train_dataset.class_center_counts}) in "
        f"{time.perf_counter() - t_ds0:.1f}s"
    )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
        generator=dl_generator,
    )

    # Model, Loss, Optimizer, Scheduler & AMP GradScaler
    start_epoch = 1
    resumed_epoch = 0
    best_val_fg_dice = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    resumed_optimizer_state: dict[str, Any] | None = None
    resumed_scheduler_state: dict[str, Any] | None = None
    resume_path: Path | None = None
    resume_source: str | None = None

    if args.resume is not None:
        resume_path = _resolve_repo_path(args.resume, PROJECT_ROOT)
        model, ckpt_meta = load_unet_checkpoint(resume_path, map_location=device)
        if model.num_classes != num_classes:
            raise ValueError(
                f"Resumed checkpoint num_classes={model.num_classes} does not match "
                f"config model.num_classes={num_classes}."
            )
        resume_source = _to_rel_posix(resume_path, PROJECT_ROOT)
        resumed_epoch = int(ckpt_meta.get("epoch", 0))
        resumed_optimizer_state = ckpt_meta.get("optimizer_state_dict")
        resumed_scheduler_state = ckpt_meta.get("scheduler_state_dict")
        prev_val = ckpt_meta.get("val_metrics", {})
        if isinstance(prev_val, Mapping) and "val_fg_dice" in prev_val:
            prev_dice = float(prev_val["val_fg_dice"])
            if math.isfinite(prev_dice):
                best_val_fg_dice = prev_dice
                best_epoch = resumed_epoch
                best_val_metrics = dict(prev_val)

        if 0 < resumed_epoch < epochs:
            start_epoch = resumed_epoch + 1
            print(
                f"[Resume] Restored checkpoint from {resume_source} (epoch={resumed_epoch}, "
                f"best_val_fg_dice={best_val_fg_dice:.4f}); continuing epochs {start_epoch}..{epochs}."
            )
            if resume_path.resolve() != output_checkpoint.resolve():
                output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resume_path, output_checkpoint)
                print(
                    f"[Resume] Seeded output checkpoint -> "
                    f"{_to_rel_posix(output_checkpoint, PROJECT_ROOT)} from {resume_source}."
                )
        else:
            print(
                f"[Resume] Loaded weights from {resume_source} (epoch={resumed_epoch}); "
                f"running fresh {epochs}-epoch fine-tuning schedule."
            )
            resumed_optimizer_state = None
            resumed_scheduler_state = None
            best_val_fg_dice = -1.0
            best_epoch = 0
            best_val_metrics = {}
    else:
        model = GrapheneUNet.from_config(cfg).to(device)

    param_count = model.count_parameters()
    trainable_count = model.count_parameters(trainable_only=True)
    criterion = build_loss_from_config(cfg).to(device)
    loss_spec = _extract_loss_spec(criterion, num_classes=num_classes)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    if resumed_optimizer_state is not None:
        optimizer.load_state_dict(resumed_optimizer_state)

    if start_epoch > 1:
        can_load_exact_scheduler = (
            isinstance(resumed_scheduler_state, Mapping)
            and int(resumed_scheduler_state.get("T_max", -1)) == epochs
            and args.lr is None
        )
        if can_load_exact_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=1e-6,
            )
            scheduler.load_state_dict(dict(resumed_scheduler_state))
        else:
            # Reconstruct exact CosineAnnealingLR recurrence for legacy checkpoints or changed T_max/lr
            saved_base_lrs = (
                resumed_scheduler_state.get("base_lrs")
                if isinstance(resumed_scheduler_state, Mapping)
                else None
            )
            if (
                args.lr is None
                and isinstance(saved_base_lrs, (list, tuple))
                and len(saved_base_lrs) == len(optimizer.param_groups)
            ):
                base_lrs = [float(v) for v in saved_base_lrs]
            elif args.lr is None:
                base_lrs = [float(g.get("initial_lr", lr)) for g in optimizer.param_groups]
            else:
                base_lrs = [float(lr) for _ in optimizer.param_groups]

            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr
                group["initial_lr"] = base_lr

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=1e-6,
                last_epoch=-1,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`",
                    category=UserWarning,
                )
                for _ in range(resumed_epoch):
                    scheduler.step()
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6,
        )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    print(
        f"[Model] GrapheneUNet | params={param_count:,} (trainable={trainable_count:,}) | "
        f"config={model.config.to_dict()}"
    )
    print(
        f"[Train] epochs={epochs}, batch_size={batch_size}, patches/epoch={patches_per_epoch}, "
        f"lr={lr:.2e}, wd={weight_decay:.2e}, grad_clip={grad_clip_norm}, "
        f"val_every={args.val_every}, early_stop_patience={early_stopping_patience}"
    )

    training_config_summary = {
        "epochs": epochs,
        "batch_size": batch_size,
        "patches_per_epoch": patches_per_epoch,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "loss": str(train_cfg.get("loss", "focal_dice")),
        "focal_gamma": float(train_cfg.get("focal_gamma", 2.0)),
        "focal_weight": float(train_cfg.get("focal_weight", 0.5)),
        "dice_weight": float(train_cfg.get("dice_weight", 0.5)),
        "bg_class_weight": float(train_cfg.get("bg_class_weight", 0.15)),
        "patch_size": patch_size,
        "eval_stride": eval_stride,
        "eval_batch_size": eval_batch_size,
        "min_area_px": min_area_px,
        "foreground_crop_prob": foreground_crop_prob,
        "contrast_clip": list(contrast_clip),
        "contrast_jitter_std": contrast_jitter_std,
        "apply_flat_field": apply_flat_field,
        "flat_field_sigma": flat_field_sigma,
        "bg_b_min_valid": bg_b_min_valid,
        "grad_clip_norm": grad_clip_norm,
        "early_stopping_patience": early_stopping_patience,
        "val_every": int(args.val_every),
    }

    split_counts = {
        "train_fit_total": len(train_records_all),
        "train_fit_used": len(train_records),
        "train_fit_valid_bg": train_dataset.num_images,
        "train_fit_skipped_invalid_bg": train_dataset.skipped_invalid_bg,
        "val_total": len(val_records_all),
        "val_used": len(val_records),
    }

    history: list[dict[str, Any]] = []
    if start_epoch > 1 and history_out.is_file():
        try:
            with history_out.open("r", encoding="utf-8") as f:
                prev_hist_payload = json.load(f)
            prev_rows = prev_hist_payload.get("history", [])
            if isinstance(prev_rows, list):
                history = [
                    dict(row)
                    for row in prev_rows
                    if isinstance(row, Mapping) and int(row.get("epoch", 0)) <= resumed_epoch
                ]
                history.sort(key=lambda r: int(r["epoch"]))
                if history:
                    print(
                        f"[Resume] Preserved {len(history)} prior history epoch(s) "
                        f"(epochs 1..{history[-1]['epoch']}) from {_to_rel_posix(history_out, PROJECT_ROOT)}."
                    )
        except Exception as exc:
            print(f"[Warning] Could not load prior history from {history_out}: {exc}")

    no_improve_val_checks = 0
    stopped_early = False
    t_train_start = time.perf_counter()

    def _build_history_payload(total_time_s: float) -> dict[str, Any]:
        return {
            "model": "unet",
            "config_path": _to_rel_posix(config_path, PROJECT_ROOT),
            "checkpoint_path": _to_rel_posix(output_checkpoint, PROJECT_ROOT),
            "splits_path": _to_rel_posix(splits_path, PROJECT_ROOT),
            "resumed_from": resume_source,
            "seed": seed,
            "device": str(device),
            "device_name": device_name,
            "amp_enabled": amp_active,
            "cache_ram": bool(args.cache_ram),
            "num_workers": num_workers,
            "parameter_count": int(param_count),
            "trainable_parameter_count": int(trainable_count),
            "model_config": model.config.to_dict(),
            "training_config": training_config_summary,
            "split_counts": split_counts,
            "selection_metric": "val_fg_dice",
            "best_epoch": int(best_epoch),
            "best_val_fg_dice": float(best_val_fg_dice) if best_epoch > 0 else 0.0,
            "best_val_metrics": best_val_metrics,
            "stopped_early": bool(stopped_early),
            "epochs_completed": len(history),
            "total_train_time_s": round(float(total_time_s), 3),
            "history": history,
        }

    for epoch in range(start_epoch, epochs + 1):
        t_ep0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device=device,
            amp_active=amp_active,
            grad_clip_norm=grad_clip_norm,
            epoch=epoch,
            total_epochs=epochs,
        )
        scheduler.step()

        run_val = (epoch % int(args.val_every) == 0) or (epoch == epochs)
        is_best = False
        val_out: dict[str, Any] | None = None

        if run_val:
            val_out = validate_epoch(
                model,
                val_dataset,
                loss_spec,
                num_classes=num_classes,
                class_names=class_names,
                patch_size=patch_size,
                eval_stride=eval_stride,
                eval_batch_size=eval_batch_size,
                min_area_px=min_area_px,
                device=device,
                amp_active=amp_active,
                epoch=epoch,
                total_epochs=epochs,
            )
            val_fg_dice = float(val_out["val_fg_dice"])
            if val_fg_dice > best_val_fg_dice + 1e-6:
                best_val_fg_dice = val_fg_dice
                best_epoch = epoch
                best_val_metrics = dict(val_out)
                no_improve_val_checks = 0
                is_best = True
                save_unet_checkpoint(
                    output_checkpoint,
                    model,
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                    epoch=epoch,
                    val_metrics=val_out,
                    config=cfg,
                )
            else:
                no_improve_val_checks += 1

        epoch_time_s = time.perf_counter() - t_ep0
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "lr": float(current_lr),
            "val_ran": bool(run_val),
            "val_loss": float(val_out["val_loss"]) if val_out is not None else None,
            "val_fg_dice": float(val_out["val_fg_dice"]) if val_out is not None else None,
            "val_fg_iou": float(val_out["val_fg_iou"]) if val_out is not None else None,
            "val_fg_precision": (
                float(val_out["val_fg_precision"]) if val_out is not None else None
            ),
            "val_fg_recall": (
                float(val_out["val_fg_recall"]) if val_out is not None else None
            ),
            "val_flake_f1": (
                float(val_out["val_flake_f1"]) if val_out is not None else None
            ),
            "val_flake_precision": (
                float(val_out["val_flake_precision"]) if val_out is not None else None
            ),
            "val_flake_recall": (
                float(val_out["val_flake_recall"]) if val_out is not None else None
            ),
            "val_flake_pr_auc": (
                float(val_out["val_flake_pr_auc"]) if val_out is not None else None
            ),
            "val_latency_ms_mean": (
                float(val_out["val_latency_ms_mean"]) if val_out is not None else None
            ),
            "epoch_time_s": round(float(epoch_time_s), 3),
            "is_best": bool(is_best),
        }
        history.append(row)

        if val_out is not None:
            marker = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
                f"train_loss={train_loss:.4f} | val_loss={val_out['val_loss']:.4f} | "
                f"val_fg_dice={val_out['val_fg_dice']:.4f} | val_fg_iou={val_out['val_fg_iou']:.4f} | "
                f"val_flake_f1={val_out['val_flake_f1']:.4f} | "
                f"val_pr_auc={val_out['val_flake_pr_auc']:.4f} | "
                f"time={epoch_time_s:.1f}s{marker}"
            )
        else:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
                f"train_loss={train_loss:.4f} | (val skipped) | time={epoch_time_s:.1f}s"
            )

        # Persist progressive history each epoch so long GPU sessions remain resumable/inspectable
        _write_json(_build_history_payload(time.perf_counter() - t_train_start), history_out)

        if (
            run_val
            and early_stopping_patience > 0
            and no_improve_val_checks >= early_stopping_patience
        ):
            stopped_early = True
            print(
                f"[EarlyStop] No improvement in val_fg_dice for {no_improve_val_checks} "
                f"consecutive validation checks (best={best_val_fg_dice:.4f} at epoch {best_epoch}). "
                "Stopping training."
            )
            break

    total_train_time_s = time.perf_counter() - t_train_start
    final_payload = _build_history_payload(total_train_time_s)
    _write_json(final_payload, history_out)

    print(
        f"\n[Done] Best checkpoint -> {_to_rel_posix(output_checkpoint, PROJECT_ROOT)} "
        f"(epoch={best_epoch}, val_fg_dice={best_val_fg_dice:.4f})"
    )
    print(
        f"[Export] Training history -> {_to_rel_posix(history_out, PROJECT_ROOT)} "
        f"(total_time={total_train_time_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
