"""Imbalance-aware segmentation losses (Focal + Dice) for rare monolayer flakes."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

__all__ = [
    "MultiClassFocalLoss",
    "MultiClassSoftDiceLoss",
    "FocalDiceLoss",
    "build_loss_from_config",
]


def _validate_non_negative_float(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite, non-boolean, and >= 0."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    return float(value)


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite, non-boolean, and > 0."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a finite strictly positive number, got {value!r}.")
    return float(value)


def _validate_int(value: int, name: str) -> int:
    """Validate that a parameter is a non-boolean integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _validate_logits_and_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    expected_num_classes: int | None = None,
) -> None:
    """Validate tensor ranks and matching batch/spatial shapes for segmentation losses."""
    if logits.ndim < 2:
        raise ValueError(
            f"Expected logits of shape (N, C, ...), got shape {tuple(logits.shape)}."
        )
    expected_target_shape = (logits.shape[0], *logits.shape[2:])
    if tuple(targets.shape) != expected_target_shape:
        raise ValueError(
            f"Target shape {tuple(targets.shape)} does not match logits batch/spatial "
            f"shape {expected_target_shape}."
        )
    if expected_num_classes is not None and logits.shape[1] != expected_num_classes:
        raise ValueError(
            f"Expected logits with {expected_num_classes} channels, "
            f"got {logits.shape[1]}."
        )


class MultiClassFocalLoss(nn.Module):
    """Numerically stable, AMP-safe multi-class Focal Loss with optional class weights.

    Computes ``-alpha_t * (1 - p_t)^gamma * log(p_t)`` in ``float32`` via
    ``log_softmax``, normalized by the sum of valid pixel weights so the loss
    magnitude stays consistent across background down-weighting choices.
    When ``gamma == 0.0``, this reduces exactly to weighted/unweighted
    ``torch.nn.functional.cross_entropy``.
    """

    class_weights: torch.Tensor | None

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Sequence[float] | torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.gamma = _validate_non_negative_float(gamma, "gamma")
        self.ignore_index = _validate_int(ignore_index, "ignore_index")

        if class_weights is not None:
            weights_tensor = torch.as_tensor(class_weights, dtype=torch.float32).clone()
            if weights_tensor.ndim != 1 or weights_tensor.numel() == 0:
                raise ValueError(
                    "class_weights must be a non-empty 1D sequence or tensor, "
                    f"got shape {tuple(weights_tensor.shape)}."
                )
            if not bool(torch.isfinite(weights_tensor).all()):
                raise ValueError("class_weights must contain only finite values.")
            if bool((weights_tensor < 0.0).any()):
                raise ValueError("class_weights must be non-negative.")
            if float(weights_tensor.sum().item()) <= 0.0:
                raise ValueError("class_weights must have a strictly positive sum.")
            self.register_buffer("class_weights", weights_tensor)
        else:
            self.register_buffer("class_weights", None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        expected_c = (
            int(self.class_weights.numel()) if self.class_weights is not None else None
        )
        _validate_logits_and_targets(logits, targets, expected_num_classes=expected_c)

        logits_f32 = logits.float()
        targets_long = targets.long()

        log_probs = F.log_softmax(logits_f32, dim=1)
        valid_mask = targets_long != self.ignore_index
        safe_targets = targets_long.masked_fill(~valid_mask, 0)

        log_pt = log_probs.gather(dim=1, index=safe_targets.unsqueeze(1)).squeeze(1)

        if self.gamma > 0.0:
            # -expm1(log_pt) == 1 - exp(log_pt) with higher accuracy near log_pt == 0
            one_minus_pt = (-torch.expm1(log_pt)).clamp(min=0.0, max=1.0)
            if self.gamma < 1.0:
                # Avoid 0^(gamma - 1) = inf gradient when pt == 1.0
                one_minus_pt = one_minus_pt.clamp(min=1e-7)
            focal_factor = one_minus_pt.pow(self.gamma)
        else:
            focal_factor = torch.ones_like(log_pt)

        valid_f = valid_mask.to(dtype=logits_f32.dtype)
        if self.class_weights is not None:
            weights = self.class_weights.to(
                device=logits_f32.device, dtype=logits_f32.dtype
            )
            alpha_t = weights[safe_targets] * valid_f
        else:
            alpha_t = valid_f

        loss_map = -alpha_t * focal_factor * log_pt
        denom = alpha_t.sum().clamp_min(1e-6)
        return loss_map.sum() / denom


class MultiClassSoftDiceLoss(nn.Module):
    """Differentiable, AMP-safe multi-class Soft Dice Loss over foreground classes.

    Computes ``(2 * intersection + smooth) / (pred_sum + target_sum + smooth)``
    per class across ``(N, H, W)`` in ``float32`` and returns ``1 - mean_dice``.
    When a rare class (e.g., 4L quadlayer) has zero ground-truth pixels in a
    mini-batch, the Laplace smoothing term keeps gradients finite while smoothly
    penalizing false-positive foreground probability mass.
    """

    def __init__(
        self,
        num_classes: int = 5,
        include_background: bool = False,
        smooth: float = 1.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.num_classes = _validate_int(num_classes, "num_classes")
        self.include_background = bool(include_background)
        min_classes = 1 if self.include_background else 2
        if self.num_classes < min_classes:
            raise ValueError(
                f"num_classes must be >= {min_classes} when "
                f"include_background={self.include_background}, got {num_classes!r}."
            )
        self.smooth = _validate_positive_float(smooth, "smooth")
        self.ignore_index = _validate_int(ignore_index, "ignore_index")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        _validate_logits_and_targets(
            logits, targets, expected_num_classes=self.num_classes
        )

        logits_f32 = logits.float()
        targets_long = targets.long()

        probs = F.softmax(logits_f32, dim=1)
        valid_mask = targets_long != self.ignore_index
        safe_targets = targets_long.masked_fill(~valid_mask, 0)

        # Flatten batch and spatial dimensions to (C, M)
        probs_flat = probs.permute(1, 0, *range(2, probs.ndim)).reshape(
            self.num_classes, -1
        )
        valid_flat = valid_mask.reshape(1, -1).to(dtype=logits_f32.dtype)
        target_oh = (
            F.one_hot(safe_targets.reshape(-1), num_classes=self.num_classes)
            .to(dtype=logits_f32.dtype)
            .transpose(0, 1)
        )

        probs_flat = probs_flat * valid_flat
        target_oh = target_oh * valid_flat

        start_c = 0 if self.include_background else 1
        p = probs_flat[start_c:]
        t = target_oh[start_c:]

        intersection = (p * t).sum(dim=1)
        cardinality = p.sum(dim=1) + t.sum(dim=1)
        dice_per_class = (2.0 * intersection + self.smooth) / (
            cardinality + self.smooth
        )
        return 1.0 - dice_per_class.mean()


class FocalDiceLoss(nn.Module):
    """Combined Focal + Foreground Soft Dice segmentation loss for graphene flakes."""

    def __init__(
        self,
        num_classes: int = 5,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        gamma: float = 2.0,
        bg_class_weight: float = 0.15,
        class_weights: Sequence[float] | torch.Tensor | None = None,
        dice_smooth: float = 1.0,
        include_background_dice: bool = False,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.num_classes = _validate_int(num_classes, "num_classes")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes!r}.")

        self.focal_weight = _validate_non_negative_float(focal_weight, "focal_weight")
        self.dice_weight = _validate_non_negative_float(dice_weight, "dice_weight")
        if self.focal_weight + self.dice_weight <= 0.0:
            raise ValueError("focal_weight + dice_weight must be strictly positive.")

        self.bg_class_weight = _validate_non_negative_float(
            bg_class_weight, "bg_class_weight"
        )
        self.gamma = _validate_non_negative_float(gamma, "gamma")
        self.dice_smooth = _validate_positive_float(dice_smooth, "dice_smooth")
        self.include_background_dice = bool(include_background_dice)
        self.ignore_index = _validate_int(ignore_index, "ignore_index")

        if class_weights is None:
            resolved_weights: Sequence[float] | torch.Tensor = [
                self.bg_class_weight
            ] + [1.0] * (self.num_classes - 1)
        else:
            w_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
            if w_tensor.ndim != 1 or int(w_tensor.numel()) != self.num_classes:
                raise ValueError(
                    f"class_weights must have length num_classes={self.num_classes}, "
                    f"got shape {tuple(w_tensor.shape)}."
                )
            resolved_weights = w_tensor

        self.focal_loss = MultiClassFocalLoss(
            gamma=self.gamma,
            class_weights=resolved_weights,
            ignore_index=self.ignore_index,
        )
        self.dice_loss = MultiClassSoftDiceLoss(
            num_classes=self.num_classes,
            include_background=self.include_background_dice,
            smooth=self.dice_smooth,
            ignore_index=self.ignore_index,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total: torch.Tensor | None = None
        if self.focal_weight > 0.0:
            total = self.focal_weight * self.focal_loss(logits, targets)
        if self.dice_weight > 0.0:
            dice_term = self.dice_weight * self.dice_loss(logits, targets)
            total = dice_term if total is None else total + dice_term
        assert total is not None
        return total


def build_loss_from_config(cfg: Mapping[str, Any]) -> nn.Module:
    """Build a configured segmentation loss module from a parsed YAML config dict.

    Reads ``model.num_classes`` and ``training.*`` keys matching
    ``configs/default.yaml``.

    Args:
        cfg: Top-level experiment configuration mapping.

    Returns:
        Instantiated PyTorch ``nn.Module`` segmentation loss.

    Raises:
        ValueError: If ``training.loss`` specifies an unsupported loss name.
    """
    model_cfg = cfg.get("model", {}) or {}
    train_cfg = cfg.get("training", {}) or {}

    num_classes = int(model_cfg.get("num_classes", 5))
    loss_name = str(train_cfg.get("loss", "focal_dice")).strip().lower()
    gamma = float(train_cfg.get("focal_gamma", 2.0))
    focal_weight = float(train_cfg.get("focal_weight", 0.5))
    dice_weight = float(train_cfg.get("dice_weight", 0.5))
    bg_class_weight = float(train_cfg.get("bg_class_weight", 0.15))
    class_weights = train_cfg.get("class_weights", None)
    dice_smooth = float(train_cfg.get("dice_smooth", 1.0))
    include_background_dice = bool(train_cfg.get("include_background_dice", False))
    ignore_index = int(train_cfg.get("ignore_index", -100))

    if loss_name == "focal_dice":
        return FocalDiceLoss(
            num_classes=num_classes,
            focal_weight=focal_weight,
            dice_weight=dice_weight,
            gamma=gamma,
            bg_class_weight=bg_class_weight,
            class_weights=class_weights,
            dice_smooth=dice_smooth,
            include_background_dice=include_background_dice,
            ignore_index=ignore_index,
        )
    if loss_name == "focal":
        resolved_weights = (
            class_weights
            if class_weights is not None
            else [bg_class_weight] + [1.0] * (num_classes - 1)
        )
        return MultiClassFocalLoss(
            gamma=gamma,
            class_weights=resolved_weights,
            ignore_index=ignore_index,
        )
    if loss_name in {"dice", "soft_dice"}:
        return MultiClassSoftDiceLoss(
            num_classes=num_classes,
            include_background=include_background_dice,
            smooth=dice_smooth,
            ignore_index=ignore_index,
        )
    if loss_name in {"cross_entropy", "ce"}:
        if class_weights is not None:
            resolved_weights = class_weights
        elif "bg_class_weight" in train_cfg:
            resolved_weights = [bg_class_weight] + [1.0] * (num_classes - 1)
        else:
            resolved_weights = None
        return MultiClassFocalLoss(
            gamma=0.0,
            class_weights=resolved_weights,
            ignore_index=ignore_index,
        )

    raise ValueError(
        f"Unsupported training.loss {loss_name!r}. Expected one of "
        "'focal_dice', 'focal', 'dice', 'cross_entropy'."
    )
