"""Fast CPU unit tests for PyTorch microscopy datasets, augmentations, and losses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from graphene_pipeline.dataset import (
    GrapheneFullImageDataset,
    GraphenePatchDataset,
    apply_microscopy_augmentations,
    image_to_contrast,
    load_rgb_image,
    load_semantic_mask,
)
from graphene_pipeline.losses import (
    FocalDiceLoss,
    MultiClassFocalLoss,
    MultiClassSoftDiceLoss,
    build_loss_from_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _save_synthetic_pair(
    directory: Path,
    stem: str,
    image_rgb: np.ndarray,
    mask: np.ndarray,
) -> tuple[Path, Path]:
    """Write a synthetic RGB PNG and 2D uint8 semantic mask PNG to disk."""
    img_path = directory / f"{stem}.png"
    msk_path = directory / f"{stem}_mask.png"
    Image.fromarray(image_rgb, mode="RGB").save(img_path)
    Image.fromarray(mask, mode="L").save(msk_path)
    return img_path, msk_path


def _make_sparse_chip(
    rng: np.random.Generator,
    *,
    height: int = 400,
    width: int = 400,
    bg_rgb: tuple[float, float, float] = (52.0, 96.0, 128.0),
    with_flakes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic ~99.6%-background SiO2 chip with tiny 1L-4L flakes."""
    bg = np.array(bg_rgb, dtype=np.float32)
    img = np.broadcast_to(bg[None, None, :], (height, width, 3)).copy()
    img += rng.normal(0.0, 0.5, size=img.shape).astype(np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)

    if with_flakes:
        contrasts = {
            1: np.array([0.14, 0.14, 0.05], dtype=np.float32),
            2: np.array([0.26, 0.26, 0.12], dtype=np.float32),
            3: np.array([0.36, 0.36, 0.18], dtype=np.float32),
            4: np.array([0.45, 0.45, 0.23], dtype=np.float32),
        }
        # Four small 12x12 flakes => 576 / 160,000 = 0.36% foreground (99.64% background)
        coords = {
            1: (30, 30),
            2: (30, width - 50),
            3: (height - 50, 30),
            4: (height - 50, width - 50),
        }
        for cls_id, (r0, c0) in coords.items():
            flake_rgb = bg * (1.0 - contrasts[cls_id])
            img[r0 : r0 + 12, c0 : c0 + 12] = flake_rgb[None, None, :]
            mask[r0 : r0 + 12, c0 : c0 + 12] = np.uint8(cls_id)

    img_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return img_u8, mask


# ---------------------------------------------------------------------------
# 1. Config & helper function tests
# ---------------------------------------------------------------------------


def test_default_config_contains_step1_step2_and_step3_keys() -> None:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Preserve Step 1 & Step 2 keys
    assert cfg["seed"] == 42
    assert cfg["data"]["patch_size"] == 256
    assert cfg["preprocessing"]["flat_field_correction"] is False
    assert cfg["contrast_gmm"]["bg_b_min_valid"] == pytest.approx(70.0)

    # Step 3 model & training keys
    assert cfg["model"]["name"] == "unet"
    assert cfg["model"]["in_channels"] == 3
    assert cfg["model"]["num_classes"] == 5
    assert cfg["model"]["base_filters"] == 32
    assert cfg["model"]["dropout"] == pytest.approx(0.1)

    train_cfg = cfg["training"]
    assert train_cfg["epochs"] == 40
    assert train_cfg["batch_size"] == 16
    assert train_cfg["learning_rate"] == pytest.approx(0.001)
    assert train_cfg["weight_decay"] == pytest.approx(0.0001)
    assert train_cfg["loss"] == "focal_dice"
    assert train_cfg["focal_gamma"] == pytest.approx(2.0)
    assert train_cfg["eval_stride"] == 192
    assert train_cfg["eval_batch_size"] == 16
    assert train_cfg["patches_per_epoch"] == 2048
    assert train_cfg["foreground_crop_prob"] == pytest.approx(0.75)
    assert train_cfg["contrast_clip"] == [-0.5, 1.0]
    assert train_cfg["contrast_jitter_std"] == pytest.approx(0.015)
    assert train_cfg["focal_weight"] == pytest.approx(0.5)
    assert train_cfg["dice_weight"] == pytest.approx(0.5)
    assert train_cfg["bg_class_weight"] == pytest.approx(0.15)
    assert train_cfg["min_area_px"] == 200
    assert train_cfg["bg_b_min_valid"] == pytest.approx(70.0)
    assert train_cfg["use_amp"] is True
    assert train_cfg["grad_clip_norm"] == pytest.approx(1.0)
    assert train_cfg["num_workers"] == 2
    assert train_cfg["early_stopping_patience"] == 10


def test_io_helpers_and_image_to_contrast_clipping(tmp_path: Path) -> None:
    img = np.full((64, 80, 3), [60, 100, 130], dtype=np.uint8)
    img[5:15, 5:15] = [255, 255, 255]  # Bright dust -> strongly negative contrast
    img[20:30, 20:30] = [0, 0, 0]      # Dark bulk graphite -> contrast ~1.0
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[20:30, 20:30] = 2

    img_path, msk_path = _save_synthetic_pair(tmp_path, "sample", img, mask)
    loaded_img = load_rgb_image(img_path)
    loaded_mask = load_semantic_mask(msk_path)

    assert loaded_img.shape == (64, 80, 3)
    assert loaded_img.dtype == np.uint8
    assert np.array_equal(loaded_img, img)
    assert loaded_mask.shape == (64, 80)
    assert loaded_mask.dtype == np.uint8
    assert np.array_equal(loaded_mask, mask)

    contrast = image_to_contrast(loaded_img, contrast_clip=(-0.5, 1.0))
    assert contrast.shape == (64, 80, 3)
    assert contrast.dtype == np.float32
    assert np.isfinite(contrast).all()
    assert float(contrast.min()) >= -0.5
    assert float(contrast.max()) <= 1.0
    # Bright dust on channel R=(60-255)/60=-3.25 must be clipped to -0.5
    assert contrast[10, 10, 0] == pytest.approx(-0.5)

    # 3-channel RGB image saved as mask must raise ValueError
    with pytest.raises(ValueError, match="2D semantic mask"):
        load_semantic_mask(img_path)


# ---------------------------------------------------------------------------
# 2. Microscopy D4 augmentations & spatial alignment
# ---------------------------------------------------------------------------


def test_microscopy_augmentations_preserve_asymmetric_l_shape_alignment() -> None:
    h, w = 32, 32
    contrast = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Asymmetric L-shaped flake with distinct vertical stem and horizontal foot
    mask[4:20, 6:10] = 1
    mask[16:20, 6:18] = 1
    # Unique marker pixel on the tip of the horizontal foot to identify all 8 D4 states
    mask[16:20, 14:18] = 2

    contrast[mask == 1] = np.array([0.20, 0.25, 0.10], dtype=np.float32)
    contrast[mask == 2] = np.array([0.45, 0.40, 0.30], dtype=np.float32)

    rng = np.random.default_rng(12345)
    seen_orientations: set[bytes] = set()
    clip_bounds = (-0.5, 1.0)

    for _ in range(120):
        aug_c, aug_m = apply_microscopy_augmentations(
            contrast,
            mask,
            rng,
            contrast_jitter_std=0.015,
            contrast_clip=clip_bounds,
        )
        assert aug_c.shape == (h, w, 3)
        assert aug_c.dtype == np.float32
        assert aug_c.flags["C_CONTIGUOUS"]
        assert aug_m.shape == (h, w)
        assert aug_m.dtype == np.uint8
        assert aug_m.flags["C_CONTIGUOUS"]
        assert np.isfinite(aug_c).all()
        assert float(aug_c.min()) >= clip_bounds[0]
        assert float(aug_c.max()) <= clip_bounds[1]

        # Exact pixel counts are preserved by every D4 symmetry
        assert int((aug_m == 1).sum()) == int((mask == 1).sum())
        assert int((aug_m == 2).sum()) == int((mask == 2).sum())

        # Exact spatial alignment between contrast signatures and semantic mask
        # Even with 3-sigma jitter (3 * 0.015 = 0.045), classes 0 (0.0), 1 (0.20), 2 (0.45) remain separated
        inferred_fg = aug_c[:, :, 0] > 0.10
        assert np.array_equal(inferred_fg, aug_m > 0)
        inferred_tip = aug_c[:, :, 0] > 0.33
        assert np.array_equal(inferred_tip, aug_m == 2)

        # torch.from_numpy must work cleanly (no negative stride errors)
        t_img = torch.from_numpy(np.ascontiguousarray(aug_c.transpose(2, 0, 1)))
        t_msk = torch.from_numpy(aug_m.astype(np.int64))
        assert t_img.shape == (3, h, w)
        assert t_msk.shape == (h, w)

        seen_orientations.add(aug_m.tobytes())

    # All 8 distinct elements of the D4 dihedral group must be visited
    assert len(seen_orientations) == 8


# ---------------------------------------------------------------------------
# 3. GraphenePatchDataset & GrapheneFullImageDataset tests
# ---------------------------------------------------------------------------


def test_patch_dataset_foreground_sampling_and_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    img, mask = _make_sparse_chip(rng, height=400, width=400, with_flakes=True)
    img_path, msk_path = _save_synthetic_pair(tmp_path, "sparse_chip", img, mask)

    n_samples = 200
    patch_size = 64
    ds_fg = GraphenePatchDataset(
        [img_path],
        [msk_path],
        patch_size=patch_size,
        patches_per_epoch=n_samples,
        foreground_crop_prob=0.75,
        contrast_clip=(-0.5, 1.0),
        bg_b_min_valid=70.0,
        augment=True,
        cache_in_ram=True,
        seed=42,
    )
    ds_rand = GraphenePatchDataset(
        [img_path],
        [msk_path],
        patch_size=patch_size,
        patches_per_epoch=n_samples,
        foreground_crop_prob=0.0,
        contrast_clip=(-0.5, 1.0),
        bg_b_min_valid=70.0,
        augment=False,
        cache_in_ram=True,
        seed=42,
    )

    assert len(ds_fg) == n_samples
    assert ds_fg.num_images == 1
    assert ds_fg.skipped_invalid_bg == 0
    assert ds_fg.class_center_counts == {1: 1, 2: 1, 3: 1, 4: 1}

    fg_hits = 0
    class_patch_hits = {1: 0, 2: 0, 3: 0, 4: 0}
    for i in range(n_samples):
        x, y = ds_fg[i]
        assert x.shape == (3, patch_size, patch_size)
        assert x.dtype == torch.float32
        assert y.shape == (patch_size, patch_size)
        assert y.dtype == torch.int64
        assert torch.isfinite(x).all()
        assert float(x.min()) >= -0.5
        assert float(x.max()) <= 1.0

        if bool((y > 0).any()):
            fg_hits += 1
        for cls_id in (1, 2, 3, 4):
            if bool((y == cls_id).any()):
                class_patch_hits[cls_id] += 1

    rand_hits = sum(1 for i in range(n_samples) if bool((ds_rand[i][1] > 0).any()))

    fg_ratio = fg_hits / n_samples
    rand_ratio = rand_hits / n_samples

    # ~75% foreground-sampled (+ small random hit chance) vs sparse random cropping
    assert 0.65 <= fg_ratio <= 0.90
    assert fg_ratio > rand_ratio + 0.40
    # Class-balanced sampling ensures every rare class 1L..4L is well represented
    for cls_id, hits in class_patch_hits.items():
        assert hits >= 20, f"Class {cls_id} underrepresented: {hits}/{n_samples}"

    # Verify clean DataLoader batching and IndexError boundary
    loader = DataLoader(ds_fg, batch_size=8, shuffle=False, num_workers=0)
    batch_x, batch_y = next(iter(loader))
    assert batch_x.shape == (8, 3, patch_size, patch_size)
    assert batch_y.shape == (8, patch_size, patch_size)

    with pytest.raises(IndexError):
        _ = ds_fg[n_samples]


def test_patch_dataset_cache_in_ram_and_invalid_bg_filtering(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    good_img_1, good_msk_1 = _make_sparse_chip(
        rng, height=160, width=160, bg_rgb=(55.0, 95.0, 125.0), with_flakes=True
    )
    good_img_2, good_msk_2 = _make_sparse_chip(
        rng, height=160, width=160, bg_rgb=(60.0, 55.0, 88.0), with_flakes=False
    )
    bad_img, bad_msk = _make_sparse_chip(
        rng, height=160, width=160, bg_rgb=(20.0, 25.0, 35.0), with_flakes=True
    )

    p1 = _save_synthetic_pair(tmp_path, "good1", good_img_1, good_msk_1)
    p2 = _save_synthetic_pair(tmp_path, "good2", good_img_2, good_msk_2)
    p3 = _save_synthetic_pair(tmp_path, "bad_bg", bad_img, bad_msk)

    img_paths = [p1[0], p2[0], p3[0]]
    msk_paths = [p1[1], p2[1], p3[1]]

    ds_disk = GraphenePatchDataset(
        img_paths,
        msk_paths,
        patch_size=64,
        patches_per_epoch=12,
        foreground_crop_prob=0.75,
        bg_b_min_valid=70.0,
        augment=False,
        cache_in_ram=False,
        seed=99,
    )
    ds_ram = GraphenePatchDataset(
        img_paths,
        msk_paths,
        patch_size=64,
        patches_per_epoch=12,
        foreground_crop_prob=0.75,
        bg_b_min_valid=70.0,
        augment=False,
        cache_in_ram=True,
        seed=99,
    )

    assert ds_disk.num_images == 2
    assert ds_disk.skipped_invalid_bg == 1
    assert ds_ram.num_images == 2
    assert ds_ram.skipped_invalid_bg == 1
    assert ds_disk.class_center_counts == ds_ram.class_center_counts

    for i in range(12):
        x_d, y_d = ds_disk[i]
        x_r, y_r = ds_ram[i]
        assert x_d.shape == x_r.shape == (3, 64, 64)
        assert x_d.dtype == x_r.dtype == torch.float32
        assert y_d.dtype == y_r.dtype == torch.int64
        assert torch.equal(y_d, y_r)
        # RAM cache stores float16 -> float32 cast, matching disk float32 closely
        assert torch.allclose(x_d, x_r, atol=2e-3, rtol=2e-3)

    # Safe fallback when EVERY frame fails bg_b_min_valid
    ds_fallback = GraphenePatchDataset(
        [p3[0]],
        [p3[1]],
        patch_size=64,
        patches_per_epoch=4,
        bg_b_min_valid=70.0,
        cache_in_ram=True,
        seed=7,
    )
    assert ds_fallback.num_images == 1
    assert ds_fallback.skipped_invalid_bg == 0
    fx, fy = ds_fallback[0]
    assert fx.shape == (3, 64, 64)
    assert fy.shape == (64, 64)


def test_patch_dataset_pads_small_images_cleanly(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    small_img, small_msk = _make_sparse_chip(
        rng, height=40, width=50, bg_rgb=(55.0, 95.0, 125.0), with_flakes=False
    )
    small_msk[10:20, 15:25] = 1
    p_img, p_msk = _save_synthetic_pair(tmp_path, "tiny", small_img, small_msk)

    ds = GraphenePatchDataset(
        [p_img],
        [p_msk],
        patch_size=64,
        patches_per_epoch=4,
        foreground_crop_prob=1.0,
        augment=False,
        cache_in_ram=False,
        seed=5,
    )
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y.shape == (64, 64)
    assert torch.isfinite(x).all()
    # Padded bottom/right border must be exact 0.0 contrast and 0 label
    assert torch.all(x[:, 40:, :] == 0.0)
    assert torch.all(x[:, :, 50:] == 0.0)
    assert torch.all(y[40:, :] == 0)
    assert torch.all(y[:, 50:] == 0)
    assert int((y == 1).sum()) == 100


def test_full_image_dataset_tensor_and_raw_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    img, mask = _make_sparse_chip(rng, height=120, width=160, with_flakes=True)
    p_img, p_msk = _save_synthetic_pair(tmp_path, "chip_uuid_001", img, mask)

    ds = GrapheneFullImageDataset(
        [p_img],
        [p_msk],
        contrast_clip=(-0.5, 1.0),
    )
    assert len(ds) == 1

    contrast_t, mask_t, image_id = ds[0]
    assert contrast_t.shape == (3, 120, 160)
    assert contrast_t.dtype == torch.float32
    assert mask_t.shape == (120, 160)
    assert mask_t.dtype == torch.int64
    assert image_id == "chip_uuid_001"
    assert torch.isfinite(contrast_t).all()
    assert float(contrast_t.min()) >= -0.5
    assert float(contrast_t.max()) <= 1.0

    raw_c, raw_m, raw_id = ds.get_raw_pair(0)
    assert raw_c.shape == (120, 160, 3)
    assert raw_c.dtype == np.float32
    assert raw_m.shape == (120, 160)
    assert raw_m.dtype == np.uint8
    assert raw_id == image_id
    assert np.allclose(raw_c.transpose(2, 0, 1), contrast_t.numpy())
    assert np.array_equal(raw_m, mask_t.numpy())


# ---------------------------------------------------------------------------
# 4. Loss function tests (Focal, Soft Dice, Combined, AMP safety, Config)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "loss_fn",
    [
        MultiClassFocalLoss(gamma=2.0, class_weights=[0.15, 1.0, 1.0, 1.0, 1.0]),
        MultiClassSoftDiceLoss(num_classes=5, include_background=False, smooth=1.0),
        FocalDiceLoss(num_classes=5, focal_weight=0.5, dice_weight=0.5, gamma=2.0, bg_class_weight=0.15),
    ],
)
def test_losses_random_perfect_all_background_and_amp_safety(loss_fn: torch.nn.Module) -> None:
    torch.manual_seed(42)
    n, c, h, w = 2, 5, 16, 16

    # 1. Random logits with all classes present -> finite positive scalar + clean grads
    targets = torch.randint(0, c, (n, h, w), dtype=torch.long)
    logits = torch.randn(n, c, h, w, requires_grad=True)
    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    # 2. Near-perfect logits (+10 on true class, -10 elsewhere) -> near-zero loss
    perfect_logits = torch.full((n, c, h, w), -10.0, dtype=torch.float32)
    perfect_logits.scatter_(1, targets.unsqueeze(1), 10.0)
    perfect_logits.requires_grad_(True)
    perfect_loss = loss_fn(perfect_logits, targets)
    assert torch.isfinite(perfect_loss)
    assert float(perfect_loss.item()) < 1e-3
    perfect_loss.backward()
    assert perfect_logits.grad is not None
    assert torch.isfinite(perfect_logits.grad).all()

    # 3. All-background batch (zero foreground pixels) -> finite scalar & clean grads
    bg_targets = torch.zeros((n, h, w), dtype=torch.long)
    bg_logits = torch.randn(n, c, h, w, requires_grad=True)
    bg_loss = loss_fn(bg_logits, bg_targets)
    assert torch.isfinite(bg_loss)
    assert float(bg_loss.item()) >= 0.0
    bg_loss.backward()
    assert bg_logits.grad is not None
    assert torch.isfinite(bg_logits.grad).all()

    # 4. FP16 and BF16 input logits (AMP safety) -> finite float32 loss & non-NaN grads
    for amp_dtype in (torch.float16, torch.bfloat16):
        amp_logits = torch.randn(n, c, h, w, dtype=amp_dtype, requires_grad=True)
        amp_loss = loss_fn(amp_logits, targets)
        assert amp_loss.dtype == torch.float32
        assert torch.isfinite(amp_loss)
        amp_loss.backward()
        assert amp_logits.grad is not None
        assert torch.isfinite(amp_logits.grad).all()


def test_focal_and_focal_dice_match_cross_entropy_when_gamma_zero() -> None:
    torch.manual_seed(123)
    logits = torch.randn(3, 5, 12, 12, dtype=torch.float32)
    targets = torch.randint(0, 5, (3, 12, 12), dtype=torch.long)

    ce_unweighted = F.cross_entropy(logits, targets)
    focal_unweighted = MultiClassFocalLoss(gamma=0.0, class_weights=None)(logits, targets)
    assert torch.allclose(focal_unweighted, ce_unweighted, atol=1e-5, rtol=1e-5)

    fd_unweighted = FocalDiceLoss(
        num_classes=5,
        focal_weight=1.0,
        dice_weight=0.0,
        gamma=0.0,
        bg_class_weight=1.0,
        class_weights=None,
    )(logits, targets)
    assert torch.allclose(fd_unweighted, ce_unweighted, atol=1e-5, rtol=1e-5)

    weights = torch.tensor([0.15, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    ce_weighted = F.cross_entropy(logits, targets, weight=weights)
    fd_weighted = FocalDiceLoss(
        num_classes=5,
        focal_weight=1.0,
        dice_weight=0.0,
        gamma=0.0,
        bg_class_weight=0.15,
        class_weights=None,
    )(logits, targets)
    assert torch.allclose(fd_weighted, ce_weighted, atol=1e-5, rtol=1e-5)


def test_losses_ignore_index_and_fractional_gamma_stability() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 8, 8, requires_grad=True)
    targets = torch.full((2, 8, 8), -100, dtype=torch.long)

    # All-ignored batch produces exact 0.0 loss with finite zero gradients
    loss_fn = FocalDiceLoss(num_classes=5, ignore_index=-100)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    assert float(loss.item()) == pytest.approx(0.0)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad == 0.0)

    # Fractional gamma (0 < gamma < 1) on extreme saturated logits must not NaN
    sat_targets = torch.randint(0, 5, (2, 8, 8), dtype=torch.long)
    sat_logits = torch.full((2, 5, 8, 8), -50.0, dtype=torch.float32)
    sat_logits.scatter_(1, sat_targets.unsqueeze(1), 50.0)
    sat_logits.requires_grad_(True)
    frac_focal = MultiClassFocalLoss(gamma=0.5)(sat_logits, sat_targets)
    assert torch.isfinite(frac_focal)
    frac_focal.backward()
    assert sat_logits.grad is not None
    assert torch.isfinite(sat_logits.grad).all()


def test_build_loss_from_config_parses_default_yaml_and_variants() -> None:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    loss_mod = build_loss_from_config(cfg)
    assert isinstance(loss_mod, FocalDiceLoss)
    assert loss_mod.num_classes == 5
    assert loss_mod.focal_weight == pytest.approx(0.5)
    assert loss_mod.dice_weight == pytest.approx(0.5)
    assert loss_mod.gamma == pytest.approx(2.0)
    assert loss_mod.bg_class_weight == pytest.approx(0.15)
    assert loss_mod.focal_loss.class_weights is not None
    assert torch.allclose(
        loss_mod.focal_loss.class_weights,
        torch.tensor([0.15, 1.0, 1.0, 1.0, 1.0]),
    )

    # Variant loss names
    assert isinstance(
        build_loss_from_config({"model": {"num_classes": 5}, "training": {"loss": "focal"}}),
        MultiClassFocalLoss,
    )
    assert isinstance(
        build_loss_from_config({"model": {"num_classes": 5}, "training": {"loss": "dice"}}),
        MultiClassSoftDiceLoss,
    )
    ce_mod = build_loss_from_config(
        {"model": {"num_classes": 5}, "training": {"loss": "cross_entropy"}}
    )
    assert isinstance(ce_mod, MultiClassFocalLoss)
    assert ce_mod.gamma == pytest.approx(0.0)

    with pytest.raises(ValueError, match="Unsupported training.loss"):
        build_loss_from_config({"training": {"loss": "unknown_loss"}})
