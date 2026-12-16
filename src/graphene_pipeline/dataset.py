"""PyTorch Dataset, image tiling, and microscopy-safe augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label as connected_components
import torch
from torch.utils.data import Dataset, get_worker_info

from graphene_pipeline.preprocessing import (
    compute_optical_contrast,
    estimate_substrate_background,
)

__all__ = [
    "load_rgb_image",
    "load_semantic_mask",
    "image_to_contrast",
    "apply_microscopy_augmentations",
    "GraphenePatchDataset",
    "GrapheneFullImageDataset",
]


def _validate_contrast_clip(
    contrast_clip: Sequence[float],
) -> tuple[float, float]:
    """Validate a (low, high) contrast clipping interval."""
    if len(contrast_clip) != 2:
        raise ValueError(
            f"contrast_clip must be a 2-element (low, high) sequence, got {contrast_clip!r}."
        )
    lo, hi = contrast_clip[0], contrast_clip[1]
    if (
        isinstance(lo, (bool, np.bool_))
        or isinstance(hi, (bool, np.bool_))
        or not np.isfinite(lo)
        or not np.isfinite(hi)
        or float(lo) >= float(hi)
    ):
        raise ValueError(
            f"contrast_clip must satisfy -inf < low < high < inf, got {contrast_clip!r}."
        )
    return float(lo), float(hi)


def _validate_positive_int(value: int, name: str) -> int:
    """Validate a strictly positive integer parameter."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    int_val = int(value)
    if int_val <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value!r}.")
    return int_val


def _validate_non_negative_float(value: float, name: str) -> float:
    """Validate a finite non-negative float parameter."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    return float(value)


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an RGB microscopy image safely with a deterministic context manager.

    Args:
        path: Path to an image file readable by Pillow.

    Returns:
        Contiguous uint8 array of shape ``(H, W, 3)``.
    """
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return np.array(rgb, dtype=np.uint8, copy=True)


def load_semantic_mask(path: str | Path) -> np.ndarray:
    """Load a 2D semantic segmentation mask safely with a context manager.

    Args:
        path: Path to a single-channel mask image file.

    Returns:
        Contiguous uint8 array of shape ``(H, W)``.

    Raises:
        ValueError: If the loaded mask is not 2D (or squeezable from ``(H, W, 1)``).
    """
    with Image.open(path) as im:
        arr = np.array(im, copy=True)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D semantic mask at {path}, got shape {arr.shape}."
        )
    return np.ascontiguousarray(arr, dtype=np.uint8)


def image_to_contrast(
    image_rgb: np.ndarray,
    *,
    apply_flat_field: bool = False,
    flat_field_sigma: float = 50.0,
    contrast_clip: tuple[float, float] = (-0.5, 1.0),
) -> np.ndarray:
    """Convert an RGB microscopy image to clipped relative RGB optical contrast.

    Reuses :func:`graphene_pipeline.preprocessing.compute_optical_contrast`,
    sanitizes any non-finite values, and clips to ``contrast_clip``.

    Args:
        image_rgb: RGB microscopy image of shape ``(H, W, 3)``.
        apply_flat_field: Whether to apply Gaussian flat-field correction before
            computing relative optical contrast.
        flat_field_sigma: Spatial Gaussian sigma (pixels) used if
            ``apply_flat_field`` is enabled.
        contrast_clip: ``(low, high)`` clipping bounds for relative contrast.

    Returns:
        Contiguous float32 contrast array of shape ``(H, W, 3)`` guaranteed free
        of NaN/Inf values.
    """
    clip_lo, clip_hi = _validate_contrast_clip(contrast_clip)
    contrast = compute_optical_contrast(
        image_rgb,
        apply_flat_field=apply_flat_field,
        sigma=flat_field_sigma,
    )
    contrast = np.nan_to_num(contrast, nan=0.0, posinf=clip_hi, neginf=clip_lo)
    np.clip(contrast, clip_lo, clip_hi, out=contrast)
    return np.ascontiguousarray(contrast, dtype=np.float32)


def apply_microscopy_augmentations(
    contrast_hwc: np.ndarray,
    mask_hw: np.ndarray,
    rng: np.random.Generator,
    *,
    contrast_jitter_std: float = 0.015,
    contrast_clip: tuple[float, float] = (-0.5, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero-dependency physics-preserving D4 symmetries and contrast jitter.

    Applies identical random horizontal flip (p=0.5), vertical flip (p=0.5), and
    90-degree rotation ``k in {0, 1, 2, 3}`` to both the optical contrast patch
    and its semantic mask, followed by a mild per-channel additive contrast
    offset ``N(0, contrast_jitter_std)`` simulating subtle substrate/illumination
    drift across SiO2/Si chips.

    Args:
        contrast_hwc: Optical contrast patch of shape ``(H, W, 3)``.
        mask_hw: Semantic label mask of shape ``(H, W)``.
        rng: NumPy random generator controlling the augmentation draw.
        contrast_jitter_std: Standard deviation of per-channel additive contrast
            offset jitter. Set to ``0.0`` to disable photometric jitter.
        contrast_clip: ``(low, high)`` bounds to clip jittered contrast values.

    Returns:
        Tuple ``(aug_contrast_hwc, aug_mask_hw)`` of contiguous NumPy arrays with
        ``aug_contrast_hwc`` in ``float32`` and ``aug_mask_hw`` preserving input
        mask dtype.

    Raises:
        ValueError: If array shapes are incompatible or parameters are invalid.
    """
    contrast = np.asarray(contrast_hwc)
    mask = np.asarray(mask_hw)
    if contrast.ndim != 3 or contrast.shape[2] != 3:
        raise ValueError(
            f"Expected contrast_hwc of shape (H, W, 3), got {contrast.shape}."
        )
    if mask.ndim != 2:
        raise ValueError(f"Expected mask_hw of shape (H, W), got {mask.shape}.")
    if contrast.shape[:2] != mask.shape:
        raise ValueError(
            f"Spatial shape mismatch: contrast {contrast.shape[:2]} vs mask {mask.shape}."
        )

    jitter_std = _validate_non_negative_float(contrast_jitter_std, "contrast_jitter_std")
    clip_lo, clip_hi = _validate_contrast_clip(contrast_clip)

    if float(rng.random()) < 0.5:
        contrast = contrast[:, ::-1, :]
        mask = mask[:, ::-1]
    if float(rng.random()) < 0.5:
        contrast = contrast[::-1, :, :]
        mask = mask[::-1, :]
    k = int(rng.integers(0, 4))
    if k > 0:
        contrast = np.rot90(contrast, k=k, axes=(0, 1))
        mask = np.rot90(mask, k=k, axes=(0, 1))

    contrast_f32 = np.ascontiguousarray(contrast, dtype=np.float32)
    if jitter_std > 0.0:
        offset = rng.normal(0.0, jitter_std, size=(1, 1, 3)).astype(np.float32)
        contrast_f32 = contrast_f32 + offset
    np.clip(contrast_f32, clip_lo, clip_hi, out=contrast_f32)

    mask_out = np.ascontiguousarray(mask)
    return contrast_f32, mask_out


def _extract_patch(
    contrast_hwc: np.ndarray,
    mask_hw: np.ndarray,
    y0: int,
    x0: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop a (patch_size, patch_size) patch, zero-padding cleanly if image is smaller."""
    h, w = mask_hw.shape
    if h >= patch_size and w >= patch_size:
        cy0 = max(0, min(int(y0), h - patch_size))
        cx0 = max(0, min(int(x0), w - patch_size))
        patch_c = contrast_hwc[cy0 : cy0 + patch_size, cx0 : cx0 + patch_size, :].astype(
            np.float32, copy=True
        )
        patch_m = mask_hw[cy0 : cy0 + patch_size, cx0 : cx0 + patch_size].copy()
        return patch_c, patch_m

    patch_c = np.zeros((patch_size, patch_size, 3), dtype=np.float32)
    patch_m = np.zeros((patch_size, patch_size), dtype=mask_hw.dtype)

    if h >= patch_size:
        src_y0 = max(0, min(int(y0), h - patch_size))
        src_y1 = src_y0 + patch_size
        dst_y1 = patch_size
    else:
        src_y0 = 0
        src_y1 = h
        dst_y1 = h

    if w >= patch_size:
        src_x0 = max(0, min(int(x0), w - patch_size))
        src_x1 = src_x0 + patch_size
        dst_x1 = patch_size
    else:
        src_x0 = 0
        src_x1 = w
        dst_x1 = w

    patch_c[:dst_y1, :dst_x1, :] = contrast_hwc[src_y0:src_y1, src_x0:src_x1, :].astype(
        np.float32, copy=False
    )
    patch_m[:dst_y1, :dst_x1] = mask_hw[src_y0:src_y1, src_x0:src_x1]
    return patch_c, patch_m


def _index_mask_centers(
    mask: np.ndarray,
    img_idx: int,
    num_classes: int,
    class_centers: dict[int, list[tuple[int, int, int]]],
) -> None:
    """Append per-flake connected-component pixel centers to ``class_centers``."""
    if mask.size == 0 or int(mask.max()) == 0:
        return

    counts = np.bincount(mask.ravel(), minlength=num_classes)
    for cls_id in range(1, num_classes):
        if int(counts[cls_id]) == 0:
            continue
        fg_bool = mask == cls_id
        ys, xs = np.nonzero(fg_bool)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        sub = fg_bool[y_min : y_max + 1, x_min : x_max + 1]
        labeled, _ = connected_components(sub)
        slices = find_objects(labeled)

        for comp_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sy, sx = sl
            cy_local = (sy.start + sy.stop - 1) // 2
            cx_local = (sx.start + sx.stop - 1) // 2
            if int(labeled[cy_local, cx_local]) == comp_id:
                cy = y_min + cy_local
                cx = x_min + cx_local
            else:
                comp_ys, comp_xs = np.nonzero(labeled[sy, sx] == comp_id)
                mid = len(comp_ys) // 2
                cy = y_min + sy.start + int(comp_ys[mid])
                cx = x_min + sx.start + int(comp_xs[mid])
            class_centers[cls_id].append((img_idx, cy, cx))


class GraphenePatchDataset(Dataset):
    """Foreground-aware, class-balanced optical contrast patch dataset for training.

    Mitigates the severe ~99.86% background imbalance in exfoliated graphene
    microscopy chips by drawing ``foreground_crop_prob`` of patches centered
    (with random spatial jitter) on connected flake instances sampled uniformly
    across present foreground classes ``1..num_classes-1``, and the remaining
    ``1 - foreground_crop_prob`` from random chip locations (including empty
    frames and bulk graphite regions).
    """

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        mask_paths: Sequence[str | Path],
        *,
        patch_size: int = 256,
        patches_per_epoch: int = 2048,
        foreground_crop_prob: float = 0.75,
        num_classes: int = 5,
        apply_flat_field: bool = False,
        flat_field_sigma: float = 50.0,
        contrast_clip: tuple[float, float] = (-0.5, 1.0),
        bg_b_min_valid: float | None = 70.0,
        augment: bool = True,
        contrast_jitter_std: float = 0.015,
        cache_in_ram: bool = False,
        seed: int = 42,
    ) -> None:
        if len(image_paths) == 0:
            raise ValueError("image_paths must be non-empty.")
        if len(image_paths) != len(mask_paths):
            raise ValueError(
                f"image_paths ({len(image_paths)}) and mask_paths ({len(mask_paths)}) "
                "must have matching lengths."
            )

        self.patch_size = _validate_positive_int(patch_size, "patch_size")
        self.patches_per_epoch = _validate_positive_int(
            patches_per_epoch, "patches_per_epoch"
        )
        if (
            isinstance(foreground_crop_prob, (bool, np.bool_))
            or not np.isfinite(foreground_crop_prob)
            or not (0.0 <= float(foreground_crop_prob) <= 1.0)
        ):
            raise ValueError(
                f"foreground_crop_prob must be in [0.0, 1.0], got {foreground_crop_prob!r}."
            )
        self.foreground_crop_prob = float(foreground_crop_prob)

        self.num_classes = _validate_positive_int(num_classes, "num_classes")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes!r}.")

        self.apply_flat_field = bool(apply_flat_field)
        if (
            isinstance(flat_field_sigma, (bool, np.bool_))
            or not np.isfinite(flat_field_sigma)
            or float(flat_field_sigma) <= 0.0
        ):
            raise ValueError(
                f"flat_field_sigma must be a finite positive number, got {flat_field_sigma!r}."
            )
        self.flat_field_sigma = float(flat_field_sigma)
        self.contrast_clip = _validate_contrast_clip(contrast_clip)

        if bg_b_min_valid is not None:
            if isinstance(bg_b_min_valid, (bool, np.bool_)) or not np.isfinite(
                bg_b_min_valid
            ):
                raise ValueError(
                    f"bg_b_min_valid must be a finite float or None, got {bg_b_min_valid!r}."
                )
            self.bg_b_min_valid: float | None = float(bg_b_min_valid)
        else:
            self.bg_b_min_valid = None

        self.augment = bool(augment)
        self.contrast_jitter_std = _validate_non_negative_float(
            contrast_jitter_std, "contrast_jitter_std"
        )
        self.cache_in_ram = bool(cache_in_ram)

        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {seed!r}.")
        self.seed = int(seed)

        raw_pairs = [(Path(ip), Path(mp)) for ip, mp in zip(image_paths, mask_paths)]
        self._image_paths: list[Path] = []
        self._mask_paths: list[Path] = []
        self._cached_contrasts: list[np.ndarray] = []
        self._cached_masks: list[np.ndarray] = []
        self._class_centers: dict[int, list[tuple[int, int, int]]] = {
            c: [] for c in range(1, self.num_classes)
        }
        self._skipped_invalid_bg: int = 0

        if self.bg_b_min_valid is not None or self.cache_in_ram:
            for img_path, msk_path in raw_pairs:
                img_rgb = load_rgb_image(img_path)
                if self.bg_b_min_valid is not None:
                    bg = estimate_substrate_background(img_rgb)
                    if float(bg[2]) < self.bg_b_min_valid:
                        self._skipped_invalid_bg += 1
                        continue

                mask = load_semantic_mask(msk_path)
                if mask.shape != img_rgb.shape[:2]:
                    raise ValueError(
                        f"Image shape {img_rgb.shape[:2]} does not match mask shape "
                        f"{mask.shape} for {img_path.name}."
                    )
                img_idx = len(self._image_paths)
                self._image_paths.append(img_path)
                self._mask_paths.append(msk_path)
                _index_mask_centers(mask, img_idx, self.num_classes, self._class_centers)

                if self.cache_in_ram:
                    contrast_f32 = image_to_contrast(
                        img_rgb,
                        apply_flat_field=self.apply_flat_field,
                        flat_field_sigma=self.flat_field_sigma,
                        contrast_clip=self.contrast_clip,
                    )
                    self._cached_contrasts.append(contrast_f32.astype(np.float16))
                    self._cached_masks.append(mask)

            # Safe fallback if every frame would have been filtered by bg_b_min_valid
            if not self._image_paths:
                self._skipped_invalid_bg = 0
                for img_path, msk_path in raw_pairs:
                    img_rgb = load_rgb_image(img_path)
                    mask = load_semantic_mask(msk_path)
                    if mask.shape != img_rgb.shape[:2]:
                        raise ValueError(
                            f"Image shape {img_rgb.shape[:2]} does not match mask shape "
                            f"{mask.shape} for {img_path.name}."
                        )
                    img_idx = len(self._image_paths)
                    self._image_paths.append(img_path)
                    self._mask_paths.append(msk_path)
                    _index_mask_centers(
                        mask, img_idx, self.num_classes, self._class_centers
                    )
                    if self.cache_in_ram:
                        contrast_f32 = image_to_contrast(
                            img_rgb,
                            apply_flat_field=self.apply_flat_field,
                            flat_field_sigma=self.flat_field_sigma,
                            contrast_clip=self.contrast_clip,
                        )
                        self._cached_contrasts.append(contrast_f32.astype(np.float16))
                        self._cached_masks.append(mask)
        else:
            for img_idx, (img_path, msk_path) in enumerate(raw_pairs):
                mask = load_semantic_mask(msk_path)
                self._image_paths.append(img_path)
                self._mask_paths.append(msk_path)
                _index_mask_centers(mask, img_idx, self.num_classes, self._class_centers)

        self._available_fg_classes: list[int] = [
            c for c in range(1, self.num_classes) if self._class_centers[c]
        ]

        # Lazily initialized RNGs for fork/spawn multi-worker safety
        self._main_rng: np.random.Generator | None = None
        self._worker_rngs: dict[tuple[int, int], np.random.Generator] = {}

    @property
    def num_images(self) -> int:
        """Number of retained training frames after optional background filtering."""
        return len(self._image_paths)

    @property
    def skipped_invalid_bg(self) -> int:
        """Number of frames filtered out due to contaminated substrate background."""
        return self._skipped_invalid_bg

    @property
    def class_center_counts(self) -> dict[int, int]:
        """Count of indexed connected-flake centers per foreground class ``1..C-1``."""
        return {c: len(centers) for c, centers in self._class_centers.items()}

    @property
    def image_paths(self) -> tuple[Path, ...]:
        """Retained image paths in dataset order."""
        return tuple(self._image_paths)

    @property
    def mask_paths(self) -> tuple[Path, ...]:
        """Retained mask paths in dataset order."""
        return tuple(self._mask_paths)

    def _get_rng(self) -> np.random.Generator:
        """Return a deterministic, multi-worker-safe NumPy Generator."""
        worker_info = get_worker_info()
        if worker_info is None:
            if self._main_rng is None:
                self._main_rng = np.random.default_rng(self.seed & 0xFFFFFFFFFFFFFFFF)
            return self._main_rng

        key = (int(worker_info.id), int(worker_info.seed))
        rng = self._worker_rngs.get(key)
        if rng is None:
            self._worker_rngs.clear()
            seed_seq = np.random.SeedSequence(
                [
                    int(self.seed) & 0xFFFFFFFFFFFFFFFF,
                    int(worker_info.id),
                    int(worker_info.seed) & 0xFFFFFFFFFFFFFFFF,
                ]
            )
            rng = np.random.default_rng(seed_seq)
            self._worker_rngs[key] = rng
        return rng

    def _load_pair(self, img_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Load or retrieve cached (contrast_hwc, mask_hw) for a retained image index."""
        if self.cache_in_ram:
            return self._cached_contrasts[img_idx], self._cached_masks[img_idx]

        img_rgb = load_rgb_image(self._image_paths[img_idx])
        mask = load_semantic_mask(self._mask_paths[img_idx])
        if mask.shape != img_rgb.shape[:2]:
            raise ValueError(
                f"Image shape {img_rgb.shape[:2]} does not match mask shape "
                f"{mask.shape} for {self._image_paths[img_idx].name}."
            )
        contrast = image_to_contrast(
            img_rgb,
            apply_flat_field=self.apply_flat_field,
            flat_field_sigma=self.flat_field_sigma,
            contrast_clip=self.contrast_clip,
        )
        return contrast, mask

    def __len__(self) -> int:
        return self.patches_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.patches_per_epoch
        if idx < 0 or idx >= self.patches_per_epoch:
            raise IndexError(
                f"Index {idx} out of range for GraphenePatchDataset "
                f"of length {self.patches_per_epoch}."
            )

        rng = self._get_rng()
        use_fg = (
            bool(self._available_fg_classes)
            and self.foreground_crop_prob > 0.0
            and (
                self.foreground_crop_prob >= 1.0
                or float(rng.random()) < self.foreground_crop_prob
            )
        )

        if use_fg:
            cls_id = self._available_fg_classes[
                int(rng.integers(0, len(self._available_fg_classes)))
            ]
            centers = self._class_centers[cls_id]
            img_idx, cy, cx = centers[int(rng.integers(0, len(centers)))]
            contrast_hwc, mask_hw = self._load_pair(img_idx)
            max_jitter = self.patch_size // 3
            if max_jitter > 0:
                dy = int(rng.integers(-max_jitter, max_jitter + 1))
                dx = int(rng.integers(-max_jitter, max_jitter + 1))
            else:
                dy = 0
                dx = 0
            y0 = cy + dy - self.patch_size // 2
            x0 = cx + dx - self.patch_size // 2
        else:
            img_idx = int(rng.integers(0, len(self._image_paths)))
            contrast_hwc, mask_hw = self._load_pair(img_idx)
            h, w = mask_hw.shape
            y0 = int(rng.integers(0, max(1, h - self.patch_size + 1)))
            x0 = int(rng.integers(0, max(1, w - self.patch_size + 1)))

        patch_c, patch_m = _extract_patch(contrast_hwc, mask_hw, y0, x0, self.patch_size)

        if self.augment:
            patch_c, patch_m = apply_microscopy_augmentations(
                patch_c,
                patch_m,
                rng,
                contrast_jitter_std=self.contrast_jitter_std,
                contrast_clip=self.contrast_clip,
            )

        patch_chw = np.ascontiguousarray(np.transpose(patch_c, (2, 0, 1)), dtype=np.float32)
        mask_i64 = np.ascontiguousarray(patch_m, dtype=np.int64)
        return torch.from_numpy(patch_chw), torch.from_numpy(mask_i64)


class GrapheneFullImageDataset(Dataset):
    """Full-resolution optical contrast dataset for validation and test evaluation."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        mask_paths: Sequence[str | Path],
        *,
        image_ids: Sequence[str] | None = None,
        apply_flat_field: bool = False,
        flat_field_sigma: float = 50.0,
        contrast_clip: tuple[float, float] = (-0.5, 1.0),
    ) -> None:
        if len(image_paths) == 0:
            raise ValueError("image_paths must be non-empty.")
        if len(image_paths) != len(mask_paths):
            raise ValueError(
                f"image_paths ({len(image_paths)}) and mask_paths ({len(mask_paths)}) "
                "must have matching lengths."
            )
        if image_ids is not None and len(image_ids) != len(image_paths):
            raise ValueError(
                f"image_ids ({len(image_ids)}) must match image_paths ({len(image_paths)})."
            )

        self.apply_flat_field = bool(apply_flat_field)
        if (
            isinstance(flat_field_sigma, (bool, np.bool_))
            or not np.isfinite(flat_field_sigma)
            or float(flat_field_sigma) <= 0.0
        ):
            raise ValueError(
                f"flat_field_sigma must be a finite positive number, got {flat_field_sigma!r}."
            )
        self.flat_field_sigma = float(flat_field_sigma)
        self.contrast_clip = _validate_contrast_clip(contrast_clip)

        self._image_paths: list[Path] = [Path(p) for p in image_paths]
        self._mask_paths: list[Path] = [Path(p) for p in mask_paths]
        self._image_ids: list[str] = (
            [str(i) for i in image_ids]
            if image_ids is not None
            else [p.stem for p in self._image_paths]
        )

    @property
    def image_paths(self) -> tuple[Path, ...]:
        """Image paths in dataset order."""
        return tuple(self._image_paths)

    @property
    def mask_paths(self) -> tuple[Path, ...]:
        """Mask paths in dataset order."""
        return tuple(self._mask_paths)

    @property
    def image_ids(self) -> tuple[str, ...]:
        """Image identifiers in dataset order."""
        return tuple(self._image_ids)

    def __len__(self) -> int:
        return len(self._image_paths)

    def get_raw_pair(self, idx: int) -> tuple[np.ndarray, np.ndarray, str]:
        """Load raw full-frame ``(contrast_hwc_f32, mask_hw_u8, image_id)`` for evaluation."""
        n = len(self._image_paths)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(
                f"Index {idx} out of range for GrapheneFullImageDataset of length {n}."
            )

        img_rgb = load_rgb_image(self._image_paths[idx])
        mask = load_semantic_mask(self._mask_paths[idx])
        if mask.shape != img_rgb.shape[:2]:
            raise ValueError(
                f"Image shape {img_rgb.shape[:2]} does not match mask shape "
                f"{mask.shape} for {self._image_paths[idx].name}."
            )
        contrast_hwc = image_to_contrast(
            img_rgb,
            apply_flat_field=self.apply_flat_field,
            flat_field_sigma=self.flat_field_sigma,
            contrast_clip=self.contrast_clip,
        )
        return contrast_hwc, mask, self._image_ids[idx]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        contrast_hwc, mask_hw, image_id = self.get_raw_pair(idx)
        contrast_chw = np.ascontiguousarray(
            np.transpose(contrast_hwc, (2, 0, 1)), dtype=np.float32
        )
        mask_i64 = np.ascontiguousarray(mask_hw, dtype=np.int64)
        return torch.from_numpy(contrast_chw), torch.from_numpy(mask_i64), image_id
