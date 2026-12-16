"""Unit tests for the two-stage Physics Contrast-GMM + Flake Classifier detector."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import pytest
import yaml

from graphene_pipeline.models.contrast_gmm import (
    ContrastGMMConfig,
    ContrastGMMDetector,
)
from graphene_pipeline.preprocessing import compute_optical_contrast

# Two physical SiO2/Si substrate batches observed in Step 1 EDA (Zenodo 2DMatGMM)
_SUBSTRATE_REGIMES: dict[str, dict[str, object]] = {
    "blue_teal": {
        "bg_rgb": np.array([52.0, 96.0, 128.0], dtype=np.float32),
        "layer_contrasts": {
            1: np.array([0.145, 0.137, 0.049], dtype=np.float32),
            2: np.array([0.260, 0.257, 0.125], dtype=np.float32),
            3: np.array([0.359, 0.358, 0.183], dtype=np.float32),
            4: np.array([0.445, 0.446, 0.225], dtype=np.float32),
        },
    },
    "violet_purple": {
        "bg_rgb": np.array([58.0, 52.0, 85.0], dtype=np.float32),
        "layer_contrasts": {
            1: np.array([0.140, 0.145, 0.085], dtype=np.float32),
            2: np.array([0.245, 0.265, 0.173], dtype=np.float32),
            3: np.array([0.343, 0.369, 0.215], dtype=np.float32),
            4: np.array([0.439, 0.470, 0.294], dtype=np.float32),
        },
    },
}


def _generate_synthetic_chip(
    regime_name: str,
    rng: np.random.Generator,
    *,
    height: int = 240,
    width: int = 320,
    include_artifacts: bool = True,
    include_touching_terraces: bool = False,
    include_small_specks: bool = False,
    only_large_1l: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Generate a realistic synthetic SiO2/graphene optical microscope frame and mask."""
    regime = _SUBSTRATE_REGIMES[regime_name]
    bg_rgb = regime["bg_rgb"]  # type: ignore[assignment]
    layer_contrasts: dict[int, np.ndarray] = regime["layer_contrasts"]  # type: ignore[assignment]

    img = np.broadcast_to(bg_rgb[None, None, :], (height, width, 3)).copy()
    img += rng.normal(0.0, 0.8, size=img.shape).astype(np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    regions: dict[str, tuple[int, int, int, int]] = {}

    def _paint_flake(r0: int, c0: int, r1: int, c1: int, cls_id: int, label_gt: bool = True) -> None:
        c_vec = layer_contrasts[cls_id]
        flake_rgb = bg_rgb * (1.0 - c_vec)
        patch = np.broadcast_to(flake_rgb[None, None, :], (r1 - r0, c1 - c0, 3)).copy()
        patch += rng.normal(0.0, 0.9, size=patch.shape).astype(np.float32)
        img[r0:r1, c0:c1] = patch
        if label_gt:
            mask[r0:r1, c0:c1] = np.uint8(cls_id)

    if only_large_1l:
        _paint_flake(30, 30, 60, 60, cls_id=1)  # 30x30 = 900 px
        regions["large_1l"] = (30, 30, 60, 60)
    else:
        if include_touching_terraces:
            # Adjacent 1L and 2L terraces sharing an exact crystal edge
            _paint_flake(25, 25, 55, 55, cls_id=1)  # 900 px
            _paint_flake(25, 55, 55, 85, cls_id=2)  # 900 px touching 1L along col=55
        else:
            _paint_flake(25, 25, 55, 55, cls_id=1)  # 900 px
            _paint_flake(25, 95, 55, 125, cls_id=2)  # 900 px

        _paint_flake(25, 165, 55, 195, cls_id=3)  # 900 px
        _paint_flake(25, 235, 55, 265, cls_id=4)  # 900 px

    if include_artifacts:
        # Bright out-of-distribution dust/glint artifact (strongly negative contrast)
        img[110:145, 30:65] = np.clip(
            230.0 + rng.normal(0.0, 4.0, size=(35, 35, 3)), 0, 255
        ).astype(np.float32)
        regions["bright_dust"] = (110, 30, 145, 65)

        # Dark out-of-distribution bulk graphite crystal (contrast > 0.90)
        img[110:150, 110:155] = np.clip(
            4.0 + rng.normal(0.0, 1.0, size=(40, 45, 3)), 0, 255
        ).astype(np.float32)
        regions["dark_bulk"] = (110, 110, 150, 155)

    if include_small_specks:
        # Sub-threshold specks (< 200 px) with valid 1L/2L contrast
        _paint_flake(170, 30, 176, 36, cls_id=1, label_gt=False)    # 36 px
        _paint_flake(170, 90, 180, 100, cls_id=2, label_gt=False)   # 100 px
        _paint_flake(170, 150, 182, 162, cls_id=3, label_gt=False)  # 144 px

    img_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return img_u8, mask, regions


def _save_pair(tmp_dir: Path, stem: str, img: np.ndarray, mask: np.ndarray) -> tuple[Path, Path]:
    img_path = tmp_dir / f"{stem}.png"
    msk_path = tmp_dir / f"{stem}_mask.png"
    Image.fromarray(img, mode="RGB").save(img_path)
    Image.fromarray(mask, mode="L").save(msk_path)
    return img_path, msk_path


@pytest.fixture()
def fitted_synthetic_detector(tmp_path: Path) -> tuple[ContrastGMMDetector, np.random.Generator]:
    """Fit a ContrastGMMDetector on 6 synthetic chips spanning both substrate batches."""
    rng = np.random.default_rng(12345)
    img_paths: list[Path] = []
    msk_paths: list[Path] = []

    for idx, regime in enumerate(["blue_teal", "violet_purple"] * 3):
        img, mask, _ = _generate_synthetic_chip(
            regime,
            rng,
            include_artifacts=True,
            include_touching_terraces=(idx % 2 == 0),
        )
        ip, mp = _save_pair(tmp_path, f"train_{idx}", img, mask)
        img_paths.append(ip)
        msk_paths.append(mp)

    cfg = ContrastGMMConfig(
        n_components_per_class=2,
        mahalanobis_threshold=3.5,
        min_area_px=200,
        max_pixels_per_class=10000,
        seed=42,
    )
    detector = ContrastGMMDetector(cfg).fit(img_paths, msk_paths)
    return detector, rng


def test_fit_predict_recovers_multilayer_flakes_and_rejects_ood_artifacts(
    fitted_synthetic_detector: tuple[ContrastGMMDetector, np.random.Generator],
) -> None:
    detector, rng = fitted_synthetic_detector
    assert detector.is_fitted_ is True
    assert detector.fitted_classes_ == [1, 2, 3, 4]
    assert detector.fit_summary_["num_images_valid"] == 6

    required_instance_keys = {
        "class_id",
        "confidence",
        "p_fg",
        "class_probs",
        "area_px",
        "area_um2",
        "bbox",
        "mask_crop",
        "centroid_x",
        "centroid_y",
        "contrast_r",
        "contrast_g",
        "contrast_b",
    }

    for regime in ("blue_teal", "violet_purple"):
        img, gt_mask, regions = _generate_synthetic_chip(
            regime,
            rng,
            include_artifacts=True,
            include_touching_terraces=True,
        )
        res = detector.predict(img)

        assert set(res.keys()) == {
            "pred_mask",
            "pred_instances",
            "all_candidates",
            "bg_rgb",
            "bg_valid",
            "latency_ms",
        }
        pred_mask = res["pred_mask"]
        assert pred_mask.shape == gt_mask.shape
        assert pred_mask.dtype == np.uint8
        assert res["bg_valid"] is True
        assert res["latency_ms"] >= 0.0
        assert len(res["bg_rgb"]) == 3

        # Every graphene layer 1L..4L is accurately recovered across both batches
        for cls_id in (1, 2, 3, 4):
            gt_c = gt_mask == cls_id
            pr_c = pred_mask == cls_id
            inter = int((gt_c & pr_c).sum())
            dice = (2.0 * inter) / max(int(gt_c.sum() + pr_c.sum()), 1)
            assert dice >= 0.95, f"Low Dice ({dice:.3f}) for class {cls_id} in {regime}"

        # Bright dust & dark bulk graphite out-of-distribution blobs are completely rejected
        for art_name in ("bright_dust", "dark_bulk"):
            r0, c0, r1, c1 = regions[art_name]
            assert int((pred_mask[r0:r1, c0:c1] > 0).sum()) == 0, (
                f"OOD artifact {art_name} triggered false positives in {regime}"
            )

        # Adjacent touching 1L and 2L terraces remain distinct instances alongside 3L & 4L
        instances = res["pred_instances"]
        assert len(instances) == 4
        assert sorted(inst["class_id"] for inst in instances) == [1, 2, 3, 4]

        for inst in instances:
            assert required_instance_keys.issubset(inst.keys())
            assert isinstance(inst["class_id"], int)
            assert 0.0 <= inst["confidence"] <= 1.0
            assert 0.0 <= inst["p_fg"] <= 1.0
            assert len(inst["class_probs"]) == detector.config.num_classes
            assert np.isclose(sum(inst["class_probs"]), 1.0, atol=1e-6)
            assert inst["area_px"] >= detector.config.min_area_px
            assert inst["area_um2"] == pytest.approx(
                inst["area_px"] * (detector.config.pixel_size_um**2)
            )
            r0, c0, r1, c1 = inst["bbox"]
            assert inst["mask_crop"].dtype == np.bool_
            assert inst["mask_crop"].shape == (r1 - r0, c1 - c0)
            assert int(inst["mask_crop"].sum()) == inst["area_px"]


def test_stage_a_bbox_prefilter_exact_equivalence(
    fitted_synthetic_detector: tuple[ContrastGMMDetector, np.random.Generator],
) -> None:
    detector, rng = fitted_synthetic_detector

    for regime in ("blue_teal", "violet_purple"):
        img, _, _ = _generate_synthetic_chip(
            regime,
            rng,
            include_artifacts=True,
            include_touching_terraces=True,
        )
        contrast = compute_optical_contrast(img)

        for tau in (2.0, 3.5, 5.0):
            mask_fast = detector._score_pixels_stage_a(
                contrast, tau, use_bbox_prefilter=True
            )
            mask_brute = detector._score_pixels_stage_a(
                contrast, tau, use_bbox_prefilter=False
            )
            assert np.array_equal(mask_fast, mask_brute), (
                f"Prefilter mismatch for {regime} at tau={tau}: "
                f"{int((mask_fast != mask_brute).sum())} differing pixels"
            )


def test_min_area_px_filters_small_specks(
    fitted_synthetic_detector: tuple[ContrastGMMDetector, np.random.Generator],
) -> None:
    detector, rng = fitted_synthetic_detector
    img, gt_mask, _ = _generate_synthetic_chip(
        "blue_teal",
        rng,
        include_artifacts=False,
        include_small_specks=True,
        only_large_1l=True,
    )

    res = detector.predict(img)
    assert len(res["pred_instances"]) == 1
    inst = res["pred_instances"][0]
    assert inst["class_id"] == 1
    assert inst["area_px"] >= detector.config.min_area_px

    # Bottom band containing the 36px, 100px, and 144px specks must remain completely zero
    assert int((res["pred_mask"][160:, :] > 0).sum()) == 0
    assert int(((res["pred_mask"] == 1) & (gt_mask == 1)).sum()) >= 850


def test_save_load_roundtrip_bit_identical(
    fitted_synthetic_detector: tuple[ContrastGMMDetector, np.random.Generator],
    tmp_path: Path,
) -> None:
    detector, rng = fitted_synthetic_detector
    img, _, _ = _generate_synthetic_chip(
        "violet_purple",
        rng,
        include_artifacts=True,
        include_touching_terraces=True,
    )

    before = detector.predict(img)
    ckpt_path = detector.save(tmp_path / "checkpoints" / "contrast_gmm.joblib")
    assert ckpt_path.exists()

    reloaded = ContrastGMMDetector.load(ckpt_path)
    after = reloaded.predict(img)

    assert np.array_equal(before["pred_mask"], after["pred_mask"])
    assert before["all_candidates"] == after["all_candidates"]
    assert before["bg_rgb"] == after["bg_rgb"]
    assert before["bg_valid"] == after["bg_valid"]
    assert len(before["pred_instances"]) == len(after["pred_instances"])

    for b_inst, a_inst in zip(before["pred_instances"], after["pred_instances"]):
        for key in b_inst:
            if key == "mask_crop":
                assert np.array_equal(b_inst[key], a_inst[key])
            else:
                assert b_inst[key] == a_inst[key]

    # Loading a non-detector joblib payload must fail cleanly with TypeError
    bad_path = tmp_path / "not_a_detector.joblib"
    joblib.dump({"not": "a_detector"}, bad_path)
    with pytest.raises(TypeError, match="ContrastGMMDetector"):
        ContrastGMMDetector.load(bad_path)


def test_predict_and_score_proposals_before_fit_raise_runtime_error() -> None:
    detector = ContrastGMMDetector()
    dummy_img = np.full((64, 64, 3), [52, 96, 128], dtype=np.uint8)
    dummy_contrast = np.zeros((64, 64, 3), dtype=np.float32)

    with pytest.raises(RuntimeError, match="fit"):
        detector.predict(dummy_img)
    with pytest.raises(RuntimeError, match="fit"):
        detector.score_proposals(dummy_img)
    with pytest.raises(RuntimeError, match="fit"):
        detector._score_pixels_stage_a(dummy_contrast, 3.5)


def test_score_proposals_and_filter_matches_predict(
    fitted_synthetic_detector: tuple[ContrastGMMDetector, np.random.Generator],
) -> None:
    detector, rng = fitted_synthetic_detector
    img, _, _ = _generate_synthetic_chip(
        "blue_teal",
        rng,
        include_artifacts=True,
        include_touching_terraces=True,
    )

    scored = detector.score_proposals(img, mahalanobis_threshold=3.5)
    for fp_thr in (0.0, 0.50, 0.99):
        direct = detector.predict(
            img,
            mahalanobis_threshold=3.5,
            fp_prob_threshold=fp_thr,
        )
        cached = detector.filter_scored_proposals(scored, fp_prob_threshold=fp_thr)
        assert np.array_equal(direct["pred_mask"], cached["pred_mask"])
        assert len(direct["pred_instances"]) == len(cached["pred_instances"])
        assert direct["all_candidates"] == cached["all_candidates"]


def test_config_from_default_yaml_and_invalid_bg_frame_skipped(tmp_path: Path) -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)

    cfg = ContrastGMMConfig.from_dict(raw_cfg)
    assert cfg.n_components_per_class == 2
    assert cfg.mahalanobis_threshold == 3.5
    assert cfg.min_area_px == 200
    assert cfg.max_pixels_per_class == 100000
    assert cfg.val_fraction == 0.20
    assert cfg.bg_b_min_valid == 70.0
    assert cfg.fp_prob_threshold == 0.50
    assert cfg.proposal_gt_iou_match == 0.30
    assert cfg.num_classes == 5
    assert cfg.pixel_size_um == 0.387
    assert cfg.apply_flat_field is False
    assert cfg.seed == 42

    # Verify a heavily tape-contaminated frame (bg_B < 70) is skipped cleanly during fit()
    rng = np.random.default_rng(7)
    valid_img, valid_mask, _ = _generate_synthetic_chip("blue_teal", rng)
    tape_img = np.full((240, 320, 3), [40, 35, 25], dtype=np.uint8)
    tape_mask = np.zeros((240, 320), dtype=np.uint8)
    tape_mask[20:60, 20:60] = 1

    p_valid, m_valid = _save_pair(tmp_path, "valid", valid_img, valid_mask)
    p_tape, m_tape = _save_pair(tmp_path, "tape", tape_img, tape_mask)

    det = ContrastGMMDetector(ContrastGMMConfig(bg_b_min_valid=70.0, min_area_px=200))
    det.fit([p_valid, p_tape], [m_valid, m_tape])
    assert det.fit_summary_["num_images_total"] == 2
    assert det.fit_summary_["num_images_valid"] == 1
    assert det.fit_summary_["num_images_skipped_invalid_bg"] == 1


def test_stage_b_classifier_filters_in_distribution_false_positives(tmp_path: Path) -> None:
    """Stage B rejects skinny, high-variance false positives proposed by Stage A."""
    rng = np.random.default_rng(999)
    img_paths: list[Path] = []
    msk_paths: list[Path] = []

    def _add_skinny_fp_streak(
        img: np.ndarray, regime_name: str, row_start: int
    ) -> tuple[int, int, int, int, np.ndarray]:
        regime = _SUBSTRATE_REGIMES[regime_name]
        bg_rgb = regime["bg_rgb"]  # type: ignore[assignment]
        c_1l = regime["layer_contrasts"][1]  # type: ignore[index]
        # Skinny 4x120 = 480 px streak (high aspect ratio ~30) with 1L-like contrast (unlabeled FP)
        r0, r1, c0, c1 = row_start, row_start + 4, 40, 160
        streak_rgb = bg_rgb * (1.0 - c_1l)
        patch = np.broadcast_to(streak_rgb[None, None, :], (r1 - r0, c1 - c0, 3)).copy()
        patch += rng.normal(0.0, 1.5, size=patch.shape).astype(np.float32)
        out = img.copy()
        out[r0:r1, c0:c1] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
        return r0, c0, r1, c1, out

    for idx, regime in enumerate(["blue_teal", "violet_purple"] * 3):
        img, mask, _ = _generate_synthetic_chip(regime, rng, include_artifacts=True)
        _, _, _, _, img = _add_skinny_fp_streak(img, regime, row_start=185)
        ip, mp = _save_pair(tmp_path, f"fp_train_{idx}", img, mask)
        img_paths.append(ip)
        msk_paths.append(mp)

    det = ContrastGMMDetector(ContrastGMMConfig(min_area_px=200, seed=42)).fit(
        img_paths, msk_paths
    )
    assert det.fit_summary_["stage_b_fitted"] is True
    assert det.fit_summary_["stage_b_label_counts"].get(0, 0) >= 4

    test_img, test_mask, _ = _generate_synthetic_chip("blue_teal", rng, include_artifacts=True)
    r0, c0, r1, c1, test_img = _add_skinny_fp_streak(test_img, "blue_teal", row_start=190)

    res = det.predict(test_img)
    # Stage A proposed the streak alongside the 4 real flakes, Stage B filtered the streak out
    assert res["all_candidates"] >= 5
    assert int((res["pred_mask"][r0:r1, c0:c1] > 0).sum()) == 0
    assert sorted(inst["class_id"] for inst in res["pred_instances"]) == [1, 2, 3, 4]
    for cls_id in (1, 2, 3, 4):
        assert int(((res["pred_mask"] == cls_id) & (test_mask == cls_id)).sum()) >= 800

