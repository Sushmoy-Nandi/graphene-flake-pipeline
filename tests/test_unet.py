"""Fast CPU unit tests for GrapheneUNet, sliding-window inference, and checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import warnings

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from graphene_pipeline.metrics import (
    FlakeDetectionEvaluator,
    SegmentationConfusionMatrix,
)
from graphene_pipeline.models.unet import (
    DoubleConv,
    GrapheneUNet,
    UNetConfig,
    load_unet_checkpoint,
    make_hann_window_2d,
    predict_full_image,
    remove_small_components,
    save_unet_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ConstantLogitModel(nn.Module):
    """Lightweight deterministic mock model mapping input channel 0 to class logits."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode deterministic spatially varying logits directly from input intensities
        b, _, h, w = x.shape
        logits = torch.zeros(
            (b, self.num_classes, h, w), dtype=x.dtype, device=x.device
        )
        # Channel 0 selects foreground class score; background has constant logit 0.5
        logits[:, 0] = 0.5 + 0.0 * self.dummy_param
        for cid in range(1, self.num_classes):
            target = float(cid)
            logits[:, cid] = 4.0 - 10.0 * torch.abs(x[:, 0] - target)
        return logits


# ---------------------------------------------------------------------------
# 1. Config, Architecture, Forward/Backward Shapes & Parameter Budget
# ---------------------------------------------------------------------------


def test_unet_config_from_default_yaml_and_flat_dict() -> None:
    """UNetConfig parses both full configs/default.yaml and flat dictionaries."""
    yaml_path = REPO_ROOT / "configs" / "default.yaml"
    with yaml_path.open("r", encoding="utf-8") as fh:
        full_cfg = yaml.safe_load(fh)

    cfg_yaml = UNetConfig.from_dict(full_cfg)
    assert cfg_yaml.in_channels == 3
    assert cfg_yaml.num_classes == 5
    assert cfg_yaml.base_filters == 32
    assert cfg_yaml.dropout == pytest.approx(0.1)

    cfg_flat = UNetConfig.from_dict(
        {"in_channels": 4, "num_classes": 3, "base_filters": 16, "dropout": 0.25, "extra": 99}
    )
    assert cfg_flat.in_channels == 4
    assert cfg_flat.num_classes == 3
    assert cfg_flat.base_filters == 16
    assert cfg_flat.dropout == pytest.approx(0.25)


def test_double_conv_dropout_toggle() -> None:
    """DoubleConv appends Dropout2d only when dropout > 0."""
    blk_no_drop = DoubleConv(3, 16, dropout=0.0)
    assert not any(isinstance(m, nn.Dropout2d) for m in blk_no_drop.modules())

    blk_drop = DoubleConv(3, 16, dropout=0.2)
    drop_layers = [m for m in blk_drop.modules() if isinstance(m, nn.Dropout2d)]
    assert len(drop_layers) == 1
    assert drop_layers[0].p == pytest.approx(0.2)


def test_unet_forward_backward_divisible_and_odd_shapes_and_param_budget() -> None:
    """GrapheneUNet handles divisible and odd shapes with finite gradients under 3M params."""
    torch.manual_seed(0)
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=32, dropout=0.1)

    n_params = model.count_parameters()
    assert 1_500_000 < n_params < 3_000_000
    assert n_params == model.count_parameters(trainable_only=True)
    assert model.config == UNetConfig(
        in_channels=3, num_classes=5, base_filters=32, dropout=0.1
    )

    # Divisible standard tile batch: (2, 3, 256, 256)
    x_div = torch.randn(2, 3, 256, 256)
    logits_div = model(x_div)
    assert logits_div.shape == (2, 5, 256, 256)
    assert logits_div.dtype == torch.float32
    assert torch.isfinite(logits_div).all()

    loss_div = logits_div.square().mean()
    loss_div.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    # Odd / non-divisible spatial input: (1, 3, 213, 307)
    model.zero_grad(set_to_none=True)
    model.eval()
    x_odd = torch.randn(1, 3, 213, 307, requires_grad=True)
    logits_odd = model(x_odd)
    assert logits_odd.shape == (1, 5, 213, 307)
    assert torch.isfinite(logits_odd).all()

    logits_odd.mean().backward()
    assert x_odd.grad is not None
    assert x_odd.grad.shape == x_odd.shape
    assert torch.isfinite(x_odd.grad).all()


# ---------------------------------------------------------------------------
# 2. Hann Window, Sliding-Window Inference & Metrics Integration
# ---------------------------------------------------------------------------


def test_make_hann_window_2d_properties() -> None:
    """2D Hann window is float32, symmetric, strictly positive, and peaks at 1.0."""
    win = make_hann_window_2d(256, min_weight=1e-2)
    assert win.shape == (256, 256)
    assert win.dtype == np.float32
    assert np.isfinite(win).all()
    assert float(win.min()) >= 1e-2 - 1e-7
    assert float(win.max()) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(win, win[::-1, :], atol=1e-6)
    assert np.allclose(win, win[:, ::-1], atol=1e-6)
    assert win[0, 0] == pytest.approx(1e-2, abs=1e-6)

    win1 = make_hann_window_2d(1)
    assert win1.shape == (1, 1)
    assert float(win1[0, 0]) == pytest.approx(1.0)


def test_predict_full_image_medium_and_small_and_metrics_integration() -> None:
    """predict_full_image produces valid masks/probs on medium & small frames and integrates with metrics."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Compact base_filters=16 keeps CPU test blazing fast while exercising the full U-Net
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=16, dropout=0.1)
    model.train()  # Verify train() mode is cleanly restored after inference

    medium_img = rng.uniform(-0.1, 0.5, size=(300, 420, 3)).astype(np.float32)
    small_img = rng.uniform(-0.1, 0.5, size=(128, 160, 3)).astype(np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_med_b2 = predict_full_image(
            model,
            medium_img,
            patch_size=256,
            stride=192,
            batch_size=2,
            device="cpu",
            use_amp=True,
            min_area_px=200,
        )
        res_med_b16 = predict_full_image(
            model,
            medium_img,
            patch_size=256,
            stride=192,
            batch_size=16,
            device="cpu",
            use_amp=True,
            min_area_px=200,
        )
        res_small = predict_full_image(
            model,
            small_img,
            patch_size=256,
            stride=192,
            batch_size=16,
            device="cpu",
            use_amp=True,
            min_area_px=200,
        )

    assert len(caught) == 0, f"Unexpected warnings during CPU inference: {[str(w.message) for w in caught]}"
    assert model.training is True

    # Medium frame assertions (300x420 -> 2x2 = 4 overlapping tiles)
    assert res_med_b2["num_tiles"] == 4
    assert res_med_b2["latency_ms"] > 0.0 and np.isfinite(res_med_b2["latency_ms"])
    assert res_med_b2["pred_mask"].shape == (300, 420)
    assert res_med_b2["pred_mask"].dtype == np.uint8
    assert int(res_med_b2["pred_mask"].min()) >= 0
    assert int(res_med_b2["pred_mask"].max()) < 5

    prob_med = res_med_b2["prob_map"]
    assert prob_med.shape == (5, 300, 420)
    assert prob_med.dtype == np.float32
    assert np.isfinite(prob_med).all()
    assert float(prob_med.min()) >= 0.0
    assert float(prob_med.max()) <= 1.0 + 1e-6
    assert np.allclose(prob_med.sum(axis=0), 1.0, atol=1e-5)

    # Batch size invariance
    assert np.allclose(res_med_b2["prob_map"], res_med_b16["prob_map"], atol=1e-5)
    assert np.array_equal(res_med_b2["pred_mask"], res_med_b16["pred_mask"])

    # Small frame assertions (128x160 < patch_size=256 -> padded to 256x256, 1 tile)
    assert res_small["num_tiles"] == 1
    assert res_small["pred_mask"].shape == (128, 160)
    assert res_small["pred_mask"].dtype == np.uint8
    prob_small = res_small["prob_map"]
    assert prob_small.shape == (5, 128, 160)
    assert prob_small.dtype == np.float32
    assert np.isfinite(prob_small).all()
    assert np.allclose(prob_small.sum(axis=0), 1.0, atol=1e-5)

    # End-to-end integration with SegmentationConfusionMatrix and FlakeDetectionEvaluator
    gt_med = np.zeros((300, 420), dtype=np.uint8)
    gt_med[40:80, 50:90] = 1  # 1600 px 1L flake
    gt_med[150:180, 220:250] = 2  # 900 px 2L flake

    gt_small = np.zeros((128, 160), dtype=np.uint8)
    gt_small[20:50, 30:60] = 3  # 900 px 3L flake

    cm = SegmentationConfusionMatrix(num_classes=5)
    det = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.5, min_area_px=200)

    cm.update(res_med_b2["pred_mask"], gt_med)
    det.update(res_med_b2["pred_mask"], gt_med, prob_map=res_med_b2["prob_map"])
    cm.update(res_small["pred_mask"], gt_small)
    det.update(res_small["pred_mask"], gt_small, prob_map=res_small["prob_map"])

    cm_res = cm.compute()
    det_res = det.compute()
    assert cm_res["num_images"] == 2
    assert det_res["num_images"] == 2
    assert np.isfinite(cm_res["foreground_macro"]["dice"])
    assert np.isfinite(det_res["foreground_macro"]["f1"])
    assert np.isfinite(det_res["foreground_macro"]["pr_auc"])


def test_predict_full_image_exact_overlap_recovery_and_cleanup() -> None:
    """Sliding-window inference recovers flakes across tile seams and filters tiny specks."""
    mock = _ConstantLogitModel(in_channels=3, num_classes=5)
    img = np.zeros((100, 110, 3), dtype=np.float32)

    # Flake 1 (class 1, 20x20 = 400 px) straddles the tile overlap boundary
    img[30:50, 35:55, 0] = 1.0
    # Tiny speckle (class 2, 5x5 = 25 px < min_area_px=100) should be cleaned up
    img[70:75, 70:75, 0] = 2.0

    gt = np.zeros((100, 110), dtype=np.uint8)
    gt[30:50, 35:55] = 1

    res = predict_full_image(
        mock,
        img,
        patch_size=64,
        stride=48,
        batch_size=2,
        device="cpu",
        min_area_px=100,
    )
    assert res["num_tiles"] == 4
    assert np.array_equal(res["pred_mask"], gt)
    assert np.allclose(res["prob_map"].sum(axis=0), 1.0, atol=1e-5)

    det = FlakeDetectionEvaluator(num_classes=5, iou_threshold=0.5, min_area_px=100)
    det.update(res["pred_mask"], gt, prob_map=res["prob_map"])
    det_res = det.compute()
    assert det_res["per_class"]["1"]["f1"] == pytest.approx(1.0)
    assert det_res["per_class"]["1"]["pr_auc"] == pytest.approx(1.0)
    assert det_res["per_class"]["2"]["pred_flakes"] == 0


# ---------------------------------------------------------------------------
# 3. Connected-Component Post-Processing (remove_small_components)
# ---------------------------------------------------------------------------


def test_remove_small_components_touching_terraces_and_speckles() -> None:
    """Removes < min_area_px speckles per class while preserving touching large terraces."""
    mask = np.zeros((120, 160), dtype=np.uint8)

    # Touching large terraces: 1L (25x25 = 625 px) + 2L (20x20 = 400 px)
    mask[10:35, 10:35] = 1
    mask[10:30, 35:55] = 2

    # Small 3L speckle (10x10 = 100 px < 200) directly touching the 1L flake
    mask[35:45, 10:20] = 3

    # Isolated small 1L speckle (12x12 = 144 px < 200)
    mask[80:92, 10:22] = 1

    # Exact-threshold 4L flake (10x20 = 200 px == 200) must be kept
    mask[70:80, 60:80] = 4

    # Two diagonally touching 2L blocks (11x10 = 110 px each -> 220 px under 8-connectivity)
    mask[60:71, 110:120] = 2
    mask[71:82, 120:130] = 2

    original_snapshot = mask.copy()
    cleaned = remove_small_components(mask, num_classes=5, min_area_px=200)

    # Input array must not be modified in-place
    assert np.array_equal(mask, original_snapshot)
    assert cleaned.dtype == np.uint8

    # Preserved components
    assert np.all(cleaned[10:35, 10:35] == 1)
    assert np.all(cleaned[10:30, 35:55] == 2)
    assert np.all(cleaned[70:80, 60:80] == 4)
    assert np.all(cleaned[60:71, 110:120] == 2)
    assert np.all(cleaned[71:82, 120:130] == 2)

    # Removed speckles
    assert np.all(cleaned[35:45, 10:20] == 0)
    assert np.all(cleaned[80:92, 10:22] == 0)
    assert int(np.count_nonzero(cleaned == 3)) == 0

    # All-background and min_area_px=0 edge cases
    empty = np.zeros((32, 32), dtype=np.uint8)
    assert np.array_equal(remove_small_components(empty, num_classes=5, min_area_px=200), empty)
    assert np.array_equal(remove_small_components(mask, num_classes=5, min_area_px=0), mask)


# ---------------------------------------------------------------------------
# 4. Checkpoint Save / Load Round-Trip (Zero PyTorch Warnings)
# ---------------------------------------------------------------------------


def test_checkpoint_save_load_bit_identical_zero_warnings(tmp_path: Path) -> None:
    """save_unet_checkpoint / load_unet_checkpoint round-trips bit-identically with zero warnings."""
    torch.manual_seed(123)
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=16, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Run 1 step so BatchNorm running stats & AdamW state tensors are non-trivial
    x_step = torch.randn(2, 3, 64, 64)
    y_step = torch.randint(0, 5, (2, 64, 64))
    loss = nn.CrossEntropyLoss()(model(x_step), y_step)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    x_eval = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        logits_orig = model(x_eval)

    ckpt_file = tmp_path / "nested" / "unet_best.pt"
    saved_path = save_unet_checkpoint(
        ckpt_file,
        model,
        optimizer_state=optimizer.state_dict(),
        epoch=7,
        val_metrics={"fg_macro_dice": np.float32(0.8125), "per_class": {"1": np.float64(0.79)}},
        config={"model": model.config, "checkpoint_dir": tmp_path},
    )
    assert saved_path == ckpt_file
    assert saved_path.is_file()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded_model, meta = load_unet_checkpoint(saved_path, map_location="cpu")

    assert len(caught) == 0, f"Unexpected warnings on checkpoint load: {[str(w.message) for w in caught]}"
    assert loaded_model.training is False
    assert loaded_model.config == model.config
    assert meta["epoch"] == 7
    assert meta["val_metrics"]["fg_macro_dice"] == pytest.approx(0.8125)
    assert meta["config"]["checkpoint_dir"] == tmp_path.as_posix()
    assert meta["optimizer_state_dict"] is not None
    assert meta["scheduler_state_dict"] is None

    # Optimizer state should restore cleanly into a fresh AdamW
    restored_opt = torch.optim.AdamW(loaded_model.parameters(), lr=1e-3)
    restored_opt.load_state_dict(meta["optimizer_state_dict"])

    with torch.inference_mode():
        logits_loaded = loaded_model(x_eval)
    assert torch.equal(logits_orig, logits_loaded)


def test_checkpoint_scheduler_state_cosine_annealing_round_trip(tmp_path: Path) -> None:
    """save/load round-trips CosineAnnealingLR under weights_only=True with exact continuous LRs."""
    torch.manual_seed(99)
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=8, dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=10, eta_min=1e-5
    )

    # Mirror an uninterrupted reference scheduler across all 10 epochs
    ref_param = nn.Parameter(torch.zeros(1))
    ref_opt = torch.optim.AdamW([ref_param], lr=1e-3, weight_decay=1e-4)
    ref_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        ref_opt, T_max=10, eta_min=1e-5
    )

    # Advance both for 4 epochs
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        ref_opt.step()
        ref_sched.step()

    expected_resume_lr = float(scheduler.get_last_lr()[0])
    expected_future_lrs: list[float] = []
    for _ in range(6):
        ref_opt.step()
        ref_sched.step()
        expected_future_lrs.append(float(ref_sched.get_last_lr()[0]))

    ckpt_path = tmp_path / "unet_with_sched.pt"
    save_unet_checkpoint(
        ckpt_path,
        model,
        optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(),
        epoch=4,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded_model, meta = load_unet_checkpoint(ckpt_path, map_location="cpu")

    assert len(caught) == 0, f"Unexpected warnings loading scheduler checkpoint: {[str(w.message) for w in caught]}"
    assert meta["epoch"] == 4
    assert meta["scheduler_state_dict"] is not None

    restored_opt = torch.optim.AdamW(loaded_model.parameters(), lr=1e-3, weight_decay=1e-4)
    restored_opt.load_state_dict(meta["optimizer_state_dict"])
    restored_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        restored_opt, T_max=10, eta_min=1e-5
    )
    restored_sched.load_state_dict(meta["scheduler_state_dict"])

    assert float(restored_sched.get_last_lr()[0]) == pytest.approx(
        expected_resume_lr, rel=1e-12, abs=1e-12
    )

    resumed_lrs: list[float] = []
    for _ in range(6):
        restored_opt.step()
        restored_sched.step()
        resumed_lrs.append(float(restored_sched.get_last_lr()[0]))

    assert resumed_lrs == pytest.approx(expected_future_lrs, rel=1e-12, abs=1e-12)

    # Backward compatibility: legacy checkpoint lacking 'scheduler_state_dict' key loads cleanly as None
    legacy_path = tmp_path / "legacy_unet.pt"
    legacy_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    legacy_payload.pop("scheduler_state_dict", None)
    torch.save(legacy_payload, legacy_path)
    _, legacy_meta = load_unet_checkpoint(legacy_path, map_location="cpu")
    assert legacy_meta["scheduler_state_dict"] is None


# ---------------------------------------------------------------------------
# 5. Fast 3-Step Synthetic Overfit Sanity Check
# ---------------------------------------------------------------------------


def test_three_step_synthetic_overfit_decreases_loss() -> None:
    """3 gradient steps on a tiny (2, 3, 64, 64) batch strictly reduce CrossEntropyLoss."""
    torch.manual_seed(7)
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=8, dropout=0.0)
    model.train()

    # Construct cleanly separable synthetic contrast squares for classes 0..4
    x = torch.zeros(2, 3, 64, 64, dtype=torch.float32)
    y = torch.zeros(2, 64, 64, dtype=torch.long)

    class_signatures = {
        1: (0.14, 0.14, 0.05),
        2: (0.26, 0.26, 0.13),
        3: (0.36, 0.36, 0.18),
        4: (0.45, 0.45, 0.23),
    }
    boxes = {
        1: (4, 24, 4, 24),
        2: (4, 24, 36, 56),
        3: (36, 56, 4, 24),
        4: (36, 56, 36, 56),
    }
    for cid, (r0, r1, c0, c1) in boxes.items():
        sig = torch.tensor(class_signatures[cid], dtype=torch.float32).view(1, 3, 1, 1)
        x[:, :, r0:r1, c0:c1] = sig
        y[:, r0:r1, c0:c1] = cid

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    losses: list[float] = []
    for _ in range(3):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    assert losses[1] < losses[0], f"Expected loss to decrease step 0->1, got {losses}"
    assert losses[2] < losses[1], f"Expected loss to decrease step 1->2, got {losses}"


# ---------------------------------------------------------------------------
# 6. Input Validation Checks
# ---------------------------------------------------------------------------


def test_input_validation_errors() -> None:
    """Invalid tiling parameters, channel counts, and shapes raise clear ValueErrors."""
    model = GrapheneUNet(in_channels=3, num_classes=5, base_filters=8, dropout=0.0)
    valid_img = np.zeros((64, 64, 3), dtype=np.float32)

    # stride > patch_size
    with pytest.raises(ValueError, match="stride"):
        predict_full_image(model, valid_img, patch_size=64, stride=96)

    # stride <= 0 and patch_size <= 0 and batch_size <= 0
    with pytest.raises(ValueError, match="stride"):
        predict_full_image(model, valid_img, patch_size=64, stride=0)
    with pytest.raises(ValueError, match="patch_size"):
        predict_full_image(model, valid_img, patch_size=0, stride=1)
    with pytest.raises(ValueError, match="batch_size"):
        predict_full_image(model, valid_img, patch_size=64, stride=32, batch_size=0)

    # Wrong channel count / wrong ndim / non-finite input
    with pytest.raises(ValueError, match="Channel mismatch"):
        predict_full_image(model, np.zeros((64, 64, 4), dtype=np.float32), patch_size=64, stride=64)
    with pytest.raises(ValueError, match="3D"):
        predict_full_image(model, np.zeros((64, 64), dtype=np.float32), patch_size=64, stride=64)
    bad_nan = valid_img.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_full_image(model, bad_nan, patch_size=64, stride=64)

    # GrapheneUNet forward and config validation
    with pytest.raises(ValueError, match="Channel mismatch"):
        model(torch.randn(1, 4, 32, 32))
    with pytest.raises(ValueError, match="spatial size"):
        model(torch.randn(1, 3, 8, 8))
    with pytest.raises(ValueError, match="dropout"):
        UNetConfig(dropout=1.0)
    with pytest.raises(ValueError, match="num_classes"):
        UNetConfig(num_classes=1)

    # Hann window, remove_small_components, and checkpoint missing file validation
    with pytest.raises(ValueError, match="patch_size"):
        make_hann_window_2d(0)
    with pytest.raises(ValueError, match="min_weight"):
        make_hann_window_2d(64, min_weight=0.0)
    with pytest.raises(ValueError, match="2D"):
        remove_small_components(np.zeros((10, 10, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="labels"):
        remove_small_components(np.full((10, 10), 7, dtype=np.uint8), num_classes=5)
    with pytest.raises(FileNotFoundError):
        load_unet_checkpoint(REPO_ROOT / "does_not_exist_unet.pt")
