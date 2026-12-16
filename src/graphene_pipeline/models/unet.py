"""Lightweight PyTorch U-Net and smooth sliding-window inference for graphene segmentation.

Provides a compact, CUDA AMP-compatible 4-level encoder-decoder U-Net engineered for
multi-class graphene flake semantic segmentation on bare-substrate-normalized RGB
optical contrast maps:

- :class:`UNetConfig`: Validated architecture configuration supporting both full YAML
  experiment dicts (reading ``cfg["model"]``) and flat dictionaries.
- :class:`DoubleConv`: ``(Conv3x3 -> BatchNorm2d -> ReLU) x 2`` building block with
  optional post-block ``Dropout2d`` to avoid BatchNorm variance-shift disharmony.
- :class:`GrapheneUNet`: 4-level encoder (``f -> 2f -> 4f -> 8f``) + 1/16-scale
  bottleneck with spatial dropout + 4-level bilinear-upsampling decoder with automatic
  skip-size alignment for arbitrary spatial dimensions and a ``1x1`` logit head
  (``2,769,349`` parameters at ``base_filters=32``).
- :func:`make_hann_window_2d`, :func:`remove_small_components`, and
  :func:`predict_full_image`: Seamless overlapping sliding-window full-chip inference
  with 2D cosine/Hann blending weights, PyTorch 2.x CUDA AMP support (clean FP32 on
  CPU), and per-class connected-component speckle cleanup directly compatible with
  :class:`graphene_pipeline.metrics.SegmentationConfusionMatrix` and
  :class:`graphene_pipeline.metrics.FlakeDetectionEvaluator`.
- :func:`save_unet_checkpoint` and :func:`load_unet_checkpoint`: Portable,
  ``weights_only=True``-safe checkpoint serialization.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, fields
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

if sys.platform == "win32":
    # Prevent Anaconda MKL + PyTorch duplicate OpenMP runtime aborts on Windows.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from skimage.measure import label as cc_label
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "UNetConfig",
    "DoubleConv",
    "UpBlock",
    "GrapheneUNet",
    "make_hann_window_2d",
    "remove_small_components",
    "predict_full_image",
    "save_unet_checkpoint",
    "load_unet_checkpoint",
]

_MIN_SPATIAL_SIZE = 16


def _validate_int(value: Any, name: str, *, min_value: int = 1) -> int:
    """Validate a non-boolean integer parameter satisfying ``>= min_value``."""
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
    """Validate a finite non-boolean float within optional bounds."""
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


@dataclass
class UNetConfig:
    """Architecture configuration for :class:`GrapheneUNet`.

    Args:
        in_channels: Number of input channels (default ``3`` for RGB optical contrast).
        num_classes: Total segmentation classes including background ``0`` (default ``5``).
        base_filters: Base feature width ``f`` at level 1; encoder widens across
            ``(f, 2f, 4f, 8f)`` (default ``32``).
        dropout: Spatial ``Dropout2d`` probability in the bottleneck block in ``[0, 1)``.
    """

    in_channels: int = 3
    num_classes: int = 5
    base_filters: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        self.in_channels = _validate_int(self.in_channels, "in_channels", min_value=1)
        self.num_classes = _validate_int(self.num_classes, "num_classes", min_value=2)
        self.base_filters = _validate_int(self.base_filters, "base_filters", min_value=1)
        self.dropout = _validate_float(
            self.dropout,
            "dropout",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=False,
        )

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> UNetConfig:
        """Build a :class:`UNetConfig` from a full YAML config dict or flat dict.

        When ``cfg`` contains a mapping under ``"model"``, architecture keys are read
        from ``cfg["model"]`` (ignoring unrelated keys such as ``"name"``); otherwise
        keys are read directly from ``cfg``.
        """
        if not isinstance(cfg, Mapping):
            raise ValueError(f"cfg must be a mapping, got {type(cfg).__name__}.")
        valid_names = {f.name for f in fields(cls)}
        source = (
            cfg["model"]
            if "model" in cfg and isinstance(cfg["model"], Mapping)
            else cfg
        )
        kwargs = {k: v for k, v in source.items() if k in valid_names}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain Python dict safe for checkpoints/JSON."""
        return {
            "in_channels": int(self.in_channels),
            "num_classes": int(self.num_classes),
            "base_filters": int(self.base_filters),
            "dropout": float(self.dropout),
        }


class DoubleConv(nn.Module):
    """Two sequential ``Conv3x3 -> BatchNorm2d -> ReLU`` layers with optional Dropout2d.

    Args:
        in_channels: Input feature channels.
        out_channels: Output feature channels.
        dropout: Optional ``Dropout2d`` probability applied after the second ReLU when
            ``dropout > 0``.
        mid_channels: Intermediate channel width after the first convolution. Defaults
            to ``out_channels``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        *,
        mid_channels: int | None = None,
    ) -> None:
        super().__init__()
        in_ch = _validate_int(in_channels, "in_channels", min_value=1)
        out_ch = _validate_int(out_channels, "out_channels", min_value=1)
        mid_ch = (
            out_ch
            if mid_channels is None
            else _validate_int(mid_channels, "mid_channels", min_value=1)
        )
        drop_p = _validate_float(
            dropout,
            "dropout",
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=False,
        )

        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if drop_p > 0.0:
            layers.append(nn.Dropout2d(p=drop_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Bilinear upsampling decoder stage with skip-connection alignment and DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        *,
        mid_channels: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=False
        )
        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels,
            dropout=dropout,
            mid_channels=mid_channels,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        target_h, target_w = skip.shape[-2], skip.shape[-1]
        if x.shape[-2] * 2 == target_h and x.shape[-1] * 2 == target_w:
            up = self.upsample(x)
        else:
            # Exact single-pass alignment for arbitrary odd/non-divisible spatial sizes.
            up = F.interpolate(
                x, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        return self.conv(torch.cat([up, skip], dim=1))


class GrapheneUNet(nn.Module):
    """Lightweight 4-level encoder-decoder U-Net for multi-class graphene segmentation.

    Architecture (with ``f = base_filters``; default ``f = 32`` -> ``2,769,349`` params):
        - Encoder (4 levels): ``in_channels -> f -> 2f -> 4f -> 8f`` with ``2x2`` max
          pooling between stages (downsampling to ``1/16`` scale for a ~188 px receptive
          field that captures bulk-graphite and tape context around thin flakes).
        - Bottleneck (``1/16`` scale): ``DoubleConv(8f -> 8f -> 4f, dropout=dropout)``,
          combining full ``8f`` semantic width with bilinear factor-2 channel halving.
        - Decoder (4 levels): Bilinear ``2x`` upsampling + spatial skip alignment +
          channel concatenation + ``DoubleConv``:
          ``(4f + 8f -> 4f -> 2f) -> (2f + 4f -> 2f -> f) -> (f + 2f -> f -> f) ->
          (f + f -> f -> f)``.
        - Output head: ``1x1`` convolution projecting ``f -> num_classes`` raw logits.

    Args:
        in_channels: Input image channels (default ``3``).
        num_classes: Number of semantic classes including background (default ``5``).
        base_filters: Base filter count ``f`` (default ``32``).
        dropout: Bottleneck ``Dropout2d`` probability in ``[0, 1)`` (default ``0.1``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_filters: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self._config = UNetConfig(
            in_channels=in_channels,
            num_classes=num_classes,
            base_filters=base_filters,
            dropout=dropout,
        )
        self.in_channels = self._config.in_channels
        self.num_classes = self._config.num_classes
        self.base_filters = self._config.base_filters
        self.dropout = self._config.dropout

        f = self.base_filters
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 4-level encoder: f -> 2f -> 4f -> 8f
        self.enc1 = DoubleConv(self.in_channels, f)
        self.enc2 = DoubleConv(f, 2 * f)
        self.enc3 = DoubleConv(2 * f, 4 * f)
        self.enc4 = DoubleConv(4 * f, 8 * f)

        # Bottleneck at 1/16 resolution with spatial dropout & bilinear factor-2 halving
        self.bottleneck = DoubleConv(
            8 * f,
            4 * f,
            dropout=self.dropout,
            mid_channels=8 * f,
        )

        # 4-level bilinear decoder with skip concatenations
        self.dec4 = UpBlock(4 * f, 8 * f, 2 * f, mid_channels=4 * f)
        self.dec3 = UpBlock(2 * f, 4 * f, f, mid_channels=2 * f)
        self.dec2 = UpBlock(f, 2 * f, f, mid_channels=f)
        self.dec1 = UpBlock(f, f, f, mid_channels=f)

        # 1x1 classification head producing raw per-class logits
        self.head = nn.Conv2d(f, self.num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming initialization for ReLU convolutions and unit BatchNorm."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                if module is self.head:
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                else:
                    nn.init.kaiming_normal_(
                        module.weight, mode="fan_out", nonlinearity="relu"
                    )
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @classmethod
    def from_config(cls, config: UNetConfig | Mapping[str, Any]) -> GrapheneUNet:
        """Instantiate :class:`GrapheneUNet` from a :class:`UNetConfig` or dict."""
        cfg = config if isinstance(config, UNetConfig) else UNetConfig.from_dict(config)
        return cls(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            base_filters=cfg.base_filters,
            dropout=cfg.dropout,
        )

    @property
    def config(self) -> UNetConfig:
        """Copy of the model's :class:`UNetConfig`."""
        return UNetConfig(**self._config.to_dict())

    def count_parameters(self, *, trainable_only: bool = False) -> int:
        """Return total (or trainable-only) scalar parameter count."""
        return sum(
            p.numel()
            for p in self.parameters()
            if (not trainable_only) or p.requires_grad
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Channel mismatch: model expects {self.in_channels} input channels, "
                f"got {x.shape[1]}."
            )
        if x.shape[2] < _MIN_SPATIAL_SIZE or x.shape[3] < _MIN_SPATIAL_SIZE:
            raise ValueError(
                f"Input spatial size (H, W)={tuple(x.shape[2:])} must be at least "
                f"({_MIN_SPATIAL_SIZE}, {_MIN_SPATIAL_SIZE}) for 4x downsampling."
            )

        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))

        b = self.bottleneck(self.pool(x4))

        d4 = self.dec4(b, x4)
        d3 = self.dec3(d4, x3)
        d2 = self.dec2(d3, x2)
        d1 = self.dec1(d2, x1)
        return self.head(d1)


# ---------------------------------------------------------------------------
# Smooth Sliding-Window Full-Image Inference & Post-Processing
# ---------------------------------------------------------------------------


def make_hann_window_2d(patch_size: int, min_weight: float = 1e-2) -> np.ndarray:
    """Build a strictly positive 2D cosine/Hann blending window of shape ``(P, P)``.

    Values peak at ``1.0`` in the tile interior and taper smoothly toward the edges,
    clamped at ``>= min_weight`` so border tiles at image edges never suffer zero
    weight division.

    Args:
        patch_size: Square tile side length ``P >= 1``.
        min_weight: Strictly positive minimum weight floor in ``(0.0, 1.0]``.

    Returns:
        Contiguous ``float32`` array of shape ``(patch_size, patch_size)``.
    """
    p = _validate_int(patch_size, "patch_size", min_value=1)
    floor = _validate_float(
        min_weight,
        "min_weight",
        min_value=0.0,
        max_value=1.0,
        min_inclusive=False,
        max_inclusive=True,
    )
    if p == 1:
        return np.ones((1, 1), dtype=np.float32)

    w1d = np.hanning(p).astype(np.float32)
    peak = float(w1d.max())
    if peak > 0.0:
        w1d = w1d / peak
    w2d = np.outer(w1d, w1d).astype(np.float32)
    np.clip(w2d, np.float32(floor), np.float32(1.0), out=w2d)
    return np.ascontiguousarray(w2d, dtype=np.float32)


def remove_small_components(
    pred_mask: np.ndarray,
    num_classes: int = 5,
    min_area_px: int = 200,
) -> np.ndarray:
    """Zero out per-class foreground connected components smaller than ``min_area_px``.

    Labels each foreground class ``1..num_classes-1`` independently using 8-connectivity
    (``skimage.measure.label(..., connectivity=2)``) restricted to tight foreground
    crops for fast execution on sparse high-resolution microscopy frames, preserving
    adjacent multi-class crystal terraces (e.g., touching 1L and 2L flakes).

    Args:
        pred_mask: 2D integer segmentation mask of shape ``(H, W)`` with labels in
            ``[0, num_classes - 1]``.
        num_classes: Total classes including background ``0`` (must be ``>= 2``).
        min_area_px: Minimum pixel area to keep a connected component (must be ``>= 0``).

    Returns:
        Cleaned ``uint8`` mask copy of shape ``(H, W)`` (input is not modified).
    """
    n_classes = _validate_int(num_classes, "num_classes", min_value=2)
    min_area = _validate_int(min_area_px, "min_area_px", min_value=0)

    mask_arr = np.asarray(pred_mask)
    if mask_arr.ndim != 2 or mask_arr.shape[0] == 0 or mask_arr.shape[1] == 0:
        raise ValueError(
            f"pred_mask must be a non-empty 2D array (H, W), got shape {mask_arr.shape}."
        )
    if not np.issubdtype(mask_arr.dtype, np.integer):
        raise ValueError(
            f"pred_mask must have an integer dtype, got dtype {mask_arr.dtype}."
        )
    m_min, m_max = int(mask_arr.min()), int(mask_arr.max())
    if m_min < 0 or m_max >= n_classes:
        raise ValueError(
            f"pred_mask labels must lie in [0, {n_classes - 1}], "
            f"got range [{m_min}, {m_max}]."
        )

    out_dtype = np.uint8 if n_classes <= 256 else mask_arr.dtype
    cleaned = np.array(mask_arr, dtype=out_dtype, copy=True)
    if min_area <= 1:
        return cleaned

    fg_mask = cleaned > 0
    fg_rows = np.flatnonzero(fg_mask.any(axis=1))
    if fg_rows.size == 0:
        return cleaned

    fg_r0, fg_r1 = int(fg_rows[0]), int(fg_rows[-1]) + 1
    fg_cols = np.flatnonzero(fg_mask[fg_r0:fg_r1].any(axis=0))
    fg_c0, fg_c1 = int(fg_cols[0]), int(fg_cols[-1]) + 1

    fg_crop = cleaned[fg_r0:fg_r1, fg_c0:fg_c1]
    class_counts = np.bincount(fg_crop.ravel(), minlength=n_classes)

    for cid in range(1, n_classes):
        total_px = int(class_counts[cid])
        if total_px == 0:
            continue
        if total_px < min_area:
            fg_crop[fg_crop == cid] = 0
            continue

        class_bin = fg_crop == cid
        c_rows = np.flatnonzero(class_bin.any(axis=1))
        cr0, cr1 = int(c_rows[0]), int(c_rows[-1]) + 1
        c_cols = np.flatnonzero(class_bin[cr0:cr1].any(axis=0))
        cc0, cc1 = int(c_cols[0]), int(c_cols[-1]) + 1

        sub_bin = class_bin[cr0:cr1, cc0:cc1]
        labeled = cc_label(sub_bin, connectivity=2)
        comp_sizes = np.bincount(labeled.ravel())
        small_labels = (comp_sizes > 0) & (comp_sizes < min_area)
        small_labels[0] = False
        if small_labels.any():
            fg_crop[cr0:cr1, cc0:cc1][small_labels[labeled]] = 0

    return cleaned


def _compute_tile_origins(length: int, patch_size: int, stride: int) -> list[int]:
    """Compute deduplicated 1D tile start indices with guaranteed end-border coverage."""
    if length <= patch_size:
        return [0]
    origins = list(range(0, length - patch_size + 1, stride))
    last_origin = length - patch_size
    if origins[-1] != last_origin:
        origins.append(last_origin)
    return origins


def predict_full_image(
    model: nn.Module,
    contrast_hwc: np.ndarray,
    *,
    patch_size: int = 256,
    stride: int = 192,
    batch_size: int = 16,
    device: str | torch.device | None = None,
    use_amp: bool = True,
    min_area_px: int = 200,
) -> dict[str, Any]:
    """Run batched overlapping sliding-window U-Net inference on a full contrast image.

    Smoothly blends overlapping tile softmax probabilities using a strictly positive
    2D Hann window, handles images smaller than ``patch_size`` via reflection/edge
    padding and unpadding, runs PyTorch 2.x CUDA AMP only on CUDA devices (clean FP32
    on CPU), and applies per-class minimum-area connected-component cleanup.

    Args:
        model: Segmentation model (typically :class:`GrapheneUNet`) mapping
            ``(B, C, P, P)`` float tensors to ``(B, K, P, P)`` logits.
        contrast_hwc: Full-image relative optical contrast array of shape ``(H, W, C)``.
        patch_size: Square sliding-window tile size in pixels (must be ``> 0``).
        stride: Sliding-window step size in pixels (must satisfy ``0 < stride <= patch_size``).
        batch_size: Maximum number of tiles evaluated per forward pass (must be ``> 0``).
        device: Inference device (e.g., ``"cuda"`` or ``"cpu"``). When ``None``, uses
            the model's current parameter device (defaulting to ``"cpu"``).
        use_amp: Enable ``torch.amp.autocast(device_type="cuda")`` when running on CUDA.
            Ignored on CPU for clean, warning-free FP32 inference.
        min_area_px: Minimum foreground connected-component area in pixels; set to ``0``
            to disable post-processing cleanup.

    Returns:
        Dictionary directly compatible with
        :meth:`graphene_pipeline.metrics.SegmentationConfusionMatrix.update` and
        :meth:`graphene_pipeline.metrics.FlakeDetectionEvaluator.update`:

        - ``"pred_mask"``: ``np.ndarray`` of shape ``(H, W)``, dtype ``uint8``.
        - ``"prob_map"``: ``np.ndarray`` of shape ``(num_classes, H, W)``, dtype
          ``float32``, summing to ``1.0`` at every pixel.
        - ``"latency_ms"``: ``float`` end-to-end inference + blending latency in ms.
        - ``"num_tiles"``: ``int`` total number of tiles evaluated.

    Raises:
        ValueError: If input dimensions, channel count, finiteness, or tiling arguments
            fail validation.
    """
    p_size = _validate_int(patch_size, "patch_size", min_value=1)
    step = _validate_int(stride, "stride", min_value=1)
    if step > p_size:
        raise ValueError(
            f"stride must satisfy 0 < stride <= patch_size, got stride={step} > "
            f"patch_size={p_size}."
        )
    b_size = _validate_int(batch_size, "batch_size", min_value=1)
    min_area = _validate_int(min_area_px, "min_area_px", min_value=0)

    arr = np.asarray(contrast_hwc)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(
            f"contrast_hwc must be a non-empty 3D array (H, W, C), got shape {arr.shape}."
        )
    if not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f"contrast_hwc must have a real numeric dtype, got dtype {arr.dtype}."
        )

    expected_in_ch = getattr(model, "in_channels", None)
    if expected_in_ch is not None and arr.shape[2] != int(expected_in_ch):
        raise ValueError(
            f"Channel mismatch: model expects {int(expected_in_ch)} channels, "
            f"got contrast_hwc with shape {arr.shape}."
        )

    img = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("contrast_hwc must contain only finite values (no NaN or Inf).")

    orig_h, orig_w, channels = img.shape

    first_param = next(model.parameters(), None)
    if device is None:
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)
        if (
            target_device.type == "cuda"
            and target_device.index is None
            and torch.cuda.is_available()
        ):
            target_device = torch.device("cuda", torch.cuda.current_device())
        if first_param is not None and first_param.device != target_device:
            model.to(target_device)

    is_cuda = target_device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", enabled=True)
        if (bool(use_amp) and is_cuda)
        else nullcontext()
    )

    was_training = model.training
    model.eval()
    try:
        if is_cuda:
            torch.cuda.synchronize(target_device)
        t0 = time.perf_counter()

        pad_h = max(0, p_size - orig_h)
        pad_w = max(0, p_size - orig_w)
        if pad_h > 0 or pad_w > 0:
            pad_mode = "reflect" if (orig_h > 1 and orig_w > 1) else "edge"
            work_img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
        else:
            work_img = img

        work_h, work_w = work_img.shape[:2]
        row_origins = _compute_tile_origins(work_h, p_size, step)
        col_origins = _compute_tile_origins(work_w, p_size, step)
        coords = [(r, c) for r in row_origins for c in col_origins]
        num_tiles = len(coords)

        window = make_hann_window_2d(p_size)
        weight_accum = np.zeros((work_h, work_w), dtype=np.float32)

        known_classes = getattr(model, "num_classes", None)
        prob_accum: np.ndarray | None = (
            np.zeros((int(known_classes), work_h, work_w), dtype=np.float32)
            if known_classes is not None
            else None
        )

        # Reusable host staging buffer avoids repeated allocations across tile batches
        batch_buf = np.empty(
            (min(b_size, num_tiles), channels, p_size, p_size), dtype=np.float32
        )

        with torch.inference_mode():
            for start in range(0, num_tiles, b_size):
                chunk = coords[start : start + b_size]
                cur_b = len(chunk)
                for idx, (r, c) in enumerate(chunk):
                    batch_buf[idx] = np.transpose(
                        work_img[r : r + p_size, c : c + p_size, :], (2, 0, 1)
                    )

                batch_tensor = torch.from_numpy(batch_buf[:cur_b]).to(
                    device=target_device, non_blocking=is_cuda
                )
                with amp_ctx:
                    logits = model(batch_tensor)
                # Compute softmax in FP32 for numerical stability under CUDA FP16 AMP
                probs_np = torch.softmax(logits.float(), dim=1).cpu().numpy()

                if prob_accum is None:
                    prob_accum = np.zeros(
                        (probs_np.shape[1], work_h, work_w), dtype=np.float32
                    )

                for idx, (r, c) in enumerate(chunk):
                    prob_accum[:, r : r + p_size, c : c + p_size] += (
                        probs_np[idx] * window[None, :, :]
                    )
                    weight_accum[r : r + p_size, c : c + p_size] += window

        assert prob_accum is not None  # Always populated since num_tiles >= 1
        prob_accum /= weight_accum[None, :, :]

        prob_map = np.ascontiguousarray(
            prob_accum[:, :orig_h, :orig_w], dtype=np.float32
        )
        num_classes = prob_map.shape[0]
        pred_mask = np.argmax(prob_map, axis=0).astype(np.uint8)
        if min_area > 0:
            pred_mask = remove_small_components(
                pred_mask,
                num_classes=num_classes,
                min_area_px=min_area,
            )

        if is_cuda:
            torch.cuda.synchronize(target_device)
        latency_ms = float((time.perf_counter() - t0) * 1000.0)
    finally:
        if was_training:
            model.train()

    return {
        "pred_mask": pred_mask,
        "prob_map": prob_map,
        "latency_ms": latency_ms,
        "num_tiles": num_tiles,
    }


# ---------------------------------------------------------------------------
# Checkpoint Persistence (weights_only=True Safe)
# ---------------------------------------------------------------------------


def _to_checkpoint_safe(obj: Any) -> Any:
    """Recursively convert values into tensors and Python primitives for ``weights_only=True``."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, UNetConfig):
        return obj.to_dict()
    if isinstance(obj, Path):
        return obj.as_posix()
    # Handle NumPy scalars before Python numeric checks (np.float64 subclasses float).
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, Mapping):
        return {
            (
                int(k)
                if isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_))
                else str(k)
            ): _to_checkpoint_safe(v)
            for k, v in obj.items()
        }
    if isinstance(obj, tuple):
        return tuple(_to_checkpoint_safe(v) for v in obj)
    if isinstance(obj, list):
        return [_to_checkpoint_safe(v) for v in obj]
    raise TypeError(
        f"Unsupported checkpoint metadata type {type(obj).__name__}; expected "
        "torch.Tensor, NumPy arrays/scalars, Path, UNetConfig, or Python primitives."
    )


def save_unet_checkpoint(
    path: str | Path,
    model: GrapheneUNet,
    *,
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    epoch: int = 0,
    val_metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Save a portable, ``weights_only=True``-compatible :class:`GrapheneUNet` checkpoint.

    All tensors are detached and moved to CPU prior to saving, and metadata values are
    normalized to pure Python primitives and tensors so :func:`load_unet_checkpoint`
    loads cleanly with ``weights_only=True`` and zero PyTorch warnings.

    Args:
        path: Output checkpoint filepath (parent directories are created automatically).
        model: :class:`GrapheneUNet` instance to persist.
        optimizer_state: Optional ``optimizer.state_dict()`` dictionary.
        scheduler_state: Optional ``scheduler.state_dict()`` dictionary.
        epoch: Training epoch number associated with this checkpoint.
        val_metrics: Optional validation metrics dictionary.
        config: Optional full experiment configuration dictionary.

    Returns:
        Resolved :class:`pathlib.Path` where the checkpoint was saved.
    """
    if not isinstance(model, GrapheneUNet):
        raise TypeError(
            f"model must be a GrapheneUNet instance, got {type(model).__name__}."
        )
    epoch_int = _validate_int(epoch, "epoch", min_value=0)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "epoch": epoch_int,
        "val_metrics": _to_checkpoint_safe(val_metrics) if val_metrics is not None else {},
        "config": _to_checkpoint_safe(config) if config is not None else {},
        "scheduler_state_dict": (
            _to_checkpoint_safe(scheduler_state) if scheduler_state is not None else None
        ),
    }
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = _to_checkpoint_safe(optimizer_state)

    torch.save(payload, out_path)
    return out_path


def load_unet_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[GrapheneUNet, dict[str, Any]]:
    """Load a :class:`GrapheneUNet` checkpoint safely using ``weights_only=True``.

    Args:
        path: Path to a checkpoint saved by :func:`save_unet_checkpoint`.
        map_location: Target device passed to :func:`torch.load` (default ``"cpu"``).

    Returns:
        Tuple ``(model, metadata)`` where ``model`` is restored in ``eval()`` mode on
        ``map_location`` and ``metadata`` contains ``model_config``, ``epoch``,
        ``val_metrics``, ``config``, ``optimizer_state_dict`` (or ``None``), and
        ``scheduler_state_dict`` (or ``None``).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint structure is missing required keys.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"U-Net checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError(
            f"Invalid checkpoint format at {ckpt_path}: expected dict, got {type(ckpt).__name__}."
        )
    if "model_config" not in ckpt or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Checkpoint at {ckpt_path} is missing required 'model_config' or "
            "'model_state_dict' keys."
        )

    unet_cfg = UNetConfig.from_dict(ckpt["model_config"])
    model = GrapheneUNet.from_config(unet_cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(torch.device(map_location))
    model.eval()

    metadata: dict[str, Any] = {
        "model_config": unet_cfg.to_dict(),
        "epoch": int(ckpt.get("epoch", 0)),
        "val_metrics": dict(ckpt.get("val_metrics", {})),
        "config": dict(ckpt.get("config", {})),
        "optimizer_state_dict": ckpt.get("optimizer_state_dict"),
        "scheduler_state_dict": ckpt.get("scheduler_state_dict"),
    }
    return model, metadata
