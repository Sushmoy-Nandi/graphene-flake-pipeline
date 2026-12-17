"""Unit tests and headless Streamlit AppTest smoke suite for ``app/demo.py``."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
DEMO_PATH = APP_DIR / "demo.py"
SAMPLE_CHIPS_DIR = APP_DIR / "sample_chips"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import demo  # noqa: E402
from graphene_pipeline.analyze import AnalysisConfig, FlakeRecord  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures & Synthetic Helpers
# ---------------------------------------------------------------------------


def _make_flake(
    *,
    flake_id: str,
    class_id: int = 1,
    area_um2: float = 200.0,
    confidence: float = 0.90,
    cleanliness: float = 0.85,
    priority: float = 0.88,
    touches_border: bool = False,
    bbox: tuple[int, int, int, int] = (40, 50, 80, 90),
) -> FlakeRecord:
    r0, c0, r1, c1 = bbox
    layer_names = {
        1: "1L_monolayer",
        2: "2L_bilayer",
        3: "3L_trilayer",
        4: "4L_quadlayer",
    }
    return FlakeRecord(
        flake_id=flake_id,
        image_id="synthetic_chip",
        model_name="contrast_gmm",
        class_id=class_id,
        layer_label=layer_names[class_id],
        area_px=max(200, int(round(area_um2 / (0.387 * 0.387)))),
        area_um2=float(area_um2),
        major_axis_um=20.0,
        minor_axis_um=12.0,
        aspect_ratio=1.67,
        solidity=0.90,
        extent=0.65,
        circularity=0.60,
        centroid_x_px=0.5 * (c0 + c1),
        centroid_y_px=0.5 * (r0 + r1),
        bbox_r0=r0,
        bbox_c0=c0,
        bbox_r1=r1,
        bbox_c1=c1,
        touches_border=touches_border,
        contrast_r=0.13,
        contrast_g=0.14,
        contrast_b=0.08,
        contrast_r_std=0.01,
        contrast_g_std=0.01,
        contrast_b_std=0.01,
        bg_r=118.0,
        bg_g=107.0,
        bg_b=171.0,
        substrate_regime="violet_purple",
        confidence=float(confidence),
        predictive_entropy=None,
        interior_contrast_std=0.01,
        residue_pixel_frac=0.0,
        cleanliness_score=float(cleanliness),
        shape_score=0.90,
        area_score=0.85,
        raman_priority_score=float(priority),
        recommended_check="Raman (2D/G ratio)" if class_id in (1, 2) else "Raman + AFM",
        verification_reason="Clean synthetic flake",
        rank=None,
    )


def _synthetic_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[FlakeRecord]]:
    img = np.full((180, 240, 3), fill_value=(115, 104, 168), dtype=np.uint8)
    mask = np.zeros((180, 240), dtype=np.uint8)
    contrast = np.zeros((180, 240, 3), dtype=np.float32)

    # Flake 1 (1L interior)
    mask[35:75, 45:95] = 1
    img[35:75, 45:95] = (100, 90, 155)
    contrast[35:75, 45:95] = (0.13, 0.14, 0.08)

    # Flake 2 (2L interior)
    mask[95:145, 130:190] = 2
    img[95:145, 130:190] = (86, 77, 145)
    contrast[95:145, 130:190] = (0.25, 0.26, 0.14)

    # Flake 3 (1L border-touching)
    mask[0:30, 0:30] = 1
    img[0:30, 0:30] = (100, 90, 155)
    contrast[0:30, 0:30] = (0.13, 0.14, 0.08)

    flakes = [
        _make_flake(
            flake_id="syn_c1_001",
            class_id=1,
            area_um2=299.5,
            confidence=0.96,
            cleanliness=0.88,
            priority=0.92,
            touches_border=False,
            bbox=(35, 45, 75, 95),
        ),
        _make_flake(
            flake_id="syn_c2_001",
            class_id=2,
            area_um2=449.3,
            confidence=0.84,
            cleanliness=0.76,
            priority=0.81,
            touches_border=False,
            bbox=(95, 130, 145, 190),
        ),
        _make_flake(
            flake_id="syn_c1_002",
            class_id=1,
            area_um2=134.8,
            confidence=0.91,
            cleanliness=0.91,
            priority=0.86,
            touches_border=True,
            bbox=(0, 0, 30, 30),
        ),
    ]
    return img, mask, contrast, flakes


# ---------------------------------------------------------------------------
# 1. Sample Chips, Packaging & Code Hygiene Tests
# ---------------------------------------------------------------------------


def test_sample_chips_exist_and_open_cleanly_with_pil() -> None:
    chips = demo.load_sample_chips(SAMPLE_CHIPS_DIR)
    assert len(chips) == 4, f"Expected 4 bundled sample chips, found {len(chips)}."

    regimes = [c["expected_regime"] for c in chips]
    assert regimes.count("blue_teal") == 2
    assert regimes.count("violet_purple") == 2

    total_bytes = 0
    for chip in chips:
        p = Path(chip["path"])
        assert p.is_file()
        total_bytes += p.stat().st_size
        with Image.open(p) as im:
            assert im.size == (1920, 1200)
            rgb = im.convert("RGB")
            arr = np.array(rgb, dtype=np.uint8)
        assert arr.shape == (1200, 1920, 3)
        assert arr.dtype == np.uint8

    assert 500_000 <= total_bytes <= 2_000_000

    readme_path = SAMPLE_CHIPS_DIR / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "10.5281/zenodo.8042835" in readme_text
    assert "MIT" in readme_text


def test_demo_has_zero_cv2_imports_and_valid_packaging() -> None:
    tree = ast.parse(DEMO_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "cv2" not in imported_roots
    assert "albumentations" not in imported_roots

    # Verify zero emoji UI decoration and locked Dark Graphite Streamlit theme config
    demo_src = DEMO_PATH.read_text(encoding="utf-8")
    for forbidden_emoji in ("🔬", "⚗️", "📊", "✨", "🚀"):
        assert forbidden_emoji not in demo_src
    theme_cfg = PROJECT_ROOT / ".streamlit" / "config.toml"
    assert theme_cfg.is_file()
    assert "#141415" in theme_cfg.read_text(encoding="utf-8")

    dockerfile = PROJECT_ROOT / "Dockerfile"
    dockerignore = PROJECT_ROOT / ".dockerignore"
    assert dockerfile.is_file()
    assert dockerignore.is_file()
    df_text = dockerfile.read_text(encoding="utf-8")
    di_text = dockerignore.read_text(encoding="utf-8")
    assert "python:3.11-slim" in df_text
    assert "https://download.pytorch.org/whl/cpu" in df_text
    assert "7860" in df_text
    assert "data/raw/" in di_text
    assert "outputs/checkpoints/" in di_text
    assert "Project Dsscription.png" in di_text


# ---------------------------------------------------------------------------
# 2. Pure Helper Function Unit Tests
# ---------------------------------------------------------------------------


def test_load_rgb_image_from_path_and_bytes() -> None:
    chips = demo.load_sample_chips(SAMPLE_CHIPS_DIR)
    chip_path = Path(chips[0]["path"])
    arr_from_path = demo.load_rgb_image(chip_path)
    arr_from_bytes = demo.load_rgb_image(chip_path.read_bytes())
    assert arr_from_path.shape == (1200, 1920, 3)
    assert arr_from_path.dtype == np.uint8
    np.testing.assert_array_equal(arr_from_path, arr_from_bytes)


def test_compute_clipped_contrast_modes() -> None:
    img, _mask, _contrast, _flakes = _synthetic_scene()
    c_raw = demo.compute_clipped_contrast(img, apply_flat_field=False, contrast_clip=(-0.5, 1.0))
    c_ff = demo.compute_clipped_contrast(
        img, apply_flat_field=True, flat_field_sigma=15.0, contrast_clip=(-0.5, 1.0)
    )
    for arr in (c_raw, c_ff):
        assert arr.shape == img.shape
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert float(arr.min()) >= -0.5
        assert float(arr.max()) <= 1.0


def test_crop_flake_thumbnail_and_border_clamping() -> None:
    img, mask, _contrast, flakes = _synthetic_scene()
    for flake in flakes:
        thumb = demo.crop_flake_thumbnail(
            img,
            flake,
            pred_mask=mask,
            output_size=128,
            draw_contour=True,
            draw_crosshair=True,
        )
        assert thumb.shape == (128, 128, 3)
        assert thumb.dtype == np.uint8

    with pytest.raises(ValueError, match="output_size"):
        demo.crop_flake_thumbnail(img, flakes[0], output_size=8)


def test_render_segmentation_overlay_and_contrast_heatmap() -> None:
    img, mask, contrast, flakes = _synthetic_scene()
    shortlist = demo.compute_top_k_shortlist(
        flakes,
        analysis_cfg=AnalysisConfig(),
        target_layers=[1, 2],
        min_area_um2=50.0,
        min_confidence=0.65,
        min_cleanliness=0.60,
        exclude_border=True,
        top_k=5,
    )
    assert len(shortlist) == 2
    assert shortlist[0].rank == 1

    overlay = demo.render_segmentation_overlay(
        img,
        mask,
        flakes,
        top_k_candidates=shortlist,
        alpha=0.35,
        show_contours=True,
        show_crosshairs=True,
        visible_layers=[1, 2],
    )
    assert overlay.ndim == 3 and overlay.shape[2] == 3
    assert overlay.dtype == np.uint8
    assert overlay.shape[0] > 0 and overlay.shape[1] > 0

    # Empty visible_layers must not paint any overlay mask
    blank_overlay = demo.render_segmentation_overlay(
        img,
        mask,
        [],
        top_k_candidates=[],
        alpha=0.5,
        show_contours=True,
        show_crosshairs=False,
        visible_layers=[],
    )
    assert blank_overlay.ndim == 3 and blank_overlay.shape[2] == 3
    assert not np.array_equal(overlay, blank_overlay)

    with pytest.raises(ValueError, match="pred_mask shape"):
        demo.render_segmentation_overlay(img, np.zeros((10, 10), dtype=np.uint8), flakes)

    fig = demo.render_contrast_heatmap(contrast)
    try:
        assert len(fig.axes) == 4  # 3 contrast panels + 1 shared colorbar
    finally:
        plt.close(fig)


def test_filter_and_sort_flakes_and_json_export() -> None:
    _img, _mask, _contrast, flakes = _synthetic_scene()
    orig_order = [f.flake_id for f in flakes]

    # Empty target layers -> empty list
    assert demo.filter_and_sort_flakes(flakes, target_layers=[]) == []

    # Exclude border & filter by layer
    only_1l = demo.filter_and_sort_flakes(
        flakes,
        target_layers=[1],
        exclude_border=True,
    )
    assert [f.flake_id for f in only_1l] == ["syn_c1_001"]

    # Sort modes
    by_area = demo.filter_and_sort_flakes(flakes, sort_by="area")
    assert [f.flake_id for f in by_area] == ["syn_c2_001", "syn_c1_001", "syn_c1_002"]

    by_clean = demo.filter_and_sort_flakes(flakes, sort_by="cleanliness")
    assert [f.flake_id for f in by_clean] == ["syn_c1_002", "syn_c1_001", "syn_c2_001"]

    by_conf = demo.filter_and_sort_flakes(flakes, sort_by="confidence")
    assert [f.flake_id for f in by_conf] == ["syn_c1_001", "syn_c1_002", "syn_c2_001"]

    by_prio = demo.filter_and_sort_flakes(flakes, sort_by="raman_priority")
    assert [f.flake_id for f in by_prio] == ["syn_c1_001", "syn_c1_002", "syn_c2_001"]

    # Original list untouched
    assert [f.flake_id for f in flakes] == orig_order

    with pytest.raises(ValueError, match="Unsupported sort_by"):
        demo.filter_and_sort_flakes(flakes, sort_by="invalid_key")

    # Strictly finite JSON formatting
    payload_str = demo.format_raman_shortlist_json(
        by_prio[:2],
        model_name="contrast_gmm",
        image_id="synthetic_chip",
        filters={"target_layers": [1, 2], "min_area_um2": 50.0, "exclude_border": False},
    )
    parsed = json.loads(payload_str)
    assert parsed["num_candidates"] == 2
    assert parsed["metadata"]["model"] == "contrast_gmm"
    assert len(parsed["candidates"]) == 2


def test_resolve_checkpoint_path_local_missing_and_url_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_ckpt_dir = tmp_path / "empty_ckpts"
    empty_ckpt_dir.mkdir()
    cache_dir = tmp_path / "cache"

    # Missing local + unset env -> clean None (never crashes)
    assert (
        demo.resolve_checkpoint_path(
            "contrast_gmm",
            checkpoints_dir=empty_ckpt_dir,
            cache_dir=cache_dir,
            env={},
        )
        is None
    )

    # Local checkpoint takes precedence over env var
    local_file = empty_ckpt_dir / "contrast_gmm.joblib"
    local_file.write_bytes(b"local-weights")
    resolved_local = demo.resolve_checkpoint_path(
        "contrast_gmm",
        checkpoints_dir=empty_ckpt_dir,
        cache_dir=cache_dir,
        env={"GRAPHENE_GMM_URL": "http://insecure.example.com/model.joblib"},
    )
    assert resolved_local == local_file

    # Filename sanitization strips Windows/POSIX traversal and unsafe chars
    assert demo.sanitize_image_id(r"..\..\evil\chip 01?.jpg") == "chip_01"
    assert demo.sanitize_image_id("/tmp/dir/my_chip-A1.png") == "my_chip-A1"
    assert demo.sanitize_image_id("...///\\\\") == "uploaded_chip"
    assert demo.sanitize_image_id(None) == "uploaded_chip"

    # Corrupt image bytes raise cleanly (handled by Tab 1 UI)
    with pytest.raises(Exception):
        demo.load_rgb_image(b"not-a-valid-image-payload")

    # Invalid URL schemes strictly rejected
    for bad_url in (
        "http://example.com/model.joblib",
        "file:///etc/passwd",
        "ftp://example.com/model.joblib",
        "https://",
        "https://example.com/has space.joblib",
    ):
        with pytest.raises(ValueError):
            demo.validate_checkpoint_url(bad_url)

    # HTTPS -> HTTP redirect downgrade must be blocked
    handler = demo._HttpsOnlyRedirectHandler()
    req = demo.urllib.request.Request("https://example.com/start")
    with pytest.raises(ValueError, match="https://"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://downgraded.example.com/model.pt")

    # Unknown model_key rejected
    with pytest.raises(ValueError, match="Unknown model_key"):
        demo.resolve_checkpoint_path("not_a_model", checkpoints_dir=empty_ckpt_dir, env={})

    # Safe https:// streaming download + atomic rename + cache reuse
    payload = b"mock-pytorch-checkpoint-bytes"
    download_calls = {"count": 0}

    class _MockResponse:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _MockResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            self._buf.close()

    class _MockOpener:
        def open(self, _req: Any, timeout: float = 30.0) -> _MockResponse:
            assert timeout > 0
            download_calls["count"] += 1
            return _MockResponse(payload)

    monkeypatch.setattr(demo.urllib.request, "build_opener", lambda *_a, **_kw: _MockOpener())
    env_with_https = {"GRAPHENE_UNET_URL": "https://example.org/releases/unet_best.pt"}
    cached_1 = demo.resolve_checkpoint_path(
        "unet",
        checkpoints_dir=empty_ckpt_dir,
        cache_dir=cache_dir,
        env=env_with_https,
    )
    assert cached_1 is not None
    assert cached_1.is_file()
    assert cached_1.read_bytes() == payload
    assert download_calls["count"] == 1
    assert not list(cache_dir.glob("*.part"))

    # Second call hits local cache without downloading again
    cached_2 = demo.resolve_checkpoint_path(
        "unet",
        checkpoints_dir=empty_ckpt_dir,
        cache_dir=cache_dir,
        env=env_with_https,
    )
    assert cached_2 == cached_1
    assert download_calls["count"] == 1


def test_benchmark_table_builders() -> None:
    gmm = demo.load_json_if_exists(PROJECT_ROOT / "data" / "metadata" / "baseline_gmm_metrics.json")
    unet = demo.load_json_if_exists(PROJECT_ROOT / "data" / "metadata" / "unet_metrics.json")
    comp_df = demo.build_benchmark_comparison_df(gmm, unet)
    layer_df = demo.build_per_layer_benchmark_df(gmm, unet)
    assert len(comp_df) == 2
    assert set(comp_df["Test Frames"].tolist()) == {1362}
    assert len(layer_df) == 4
    assert demo.build_benchmark_comparison_df(None, None).empty


# ---------------------------------------------------------------------------
# 3. Headless Streamlit AppTest End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_streamlit_apptest_smoke_all_tabs() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_PATH), default_timeout=60)
    at.run()

    # Zero uncaught exceptions on initial boot
    assert not at.exception, f"Uncaught Streamlit exception: {at.exception}"
    assert len(at.tabs) == 3

    # Verify Tab 1 rendered either real Contrast-GMM metrics or graceful missing-ckpt hint
    metric_labels = [m.label for m in at.metric]
    local_gmm = PROJECT_ROOT / "outputs" / "checkpoints" / "contrast_gmm.joblib"
    if local_gmm.is_file():
        assert "Substrate" in metric_labels
        assert "Detected flakes" in metric_labels
        assert "Latency" in metric_labels
    else:
        assert len(at.warning) >= 1

    # Verify Tab 2 surrogate + SHAP metrics and simulated transparency banner rendered
    assert any("CV R²" in lbl for lbl in metric_labels)
    assert any("Predicted yield" in lbl for lbl in metric_labels)
    assert len(at.info) >= 1

    # Verify Tab 3 yield report summary metric is populated when report JSON exists
    yield_report_path = PROJECT_ROOT / "data" / "metadata" / "yield_optimization_report.json"
    if yield_report_path.is_file():
        tab3_r2_metrics = [m for m in at.metric if m.label == "Surrogate 5-fold CV R²"]
        assert len(tab3_r2_metrics) == 1
        assert float(tab3_r2_metrics[0].value) > 0.50

    # Switch Tab 1 inspection view to Relative optical contrast & re-run
    view_radio = at.radio(key="tab1_view_mode")
    if local_gmm.is_file():
        view_radio.set_value("Relative optical contrast")
        at.run()
        assert not at.exception, f"Exception switching contrast view: {at.exception}"

    # Trigger Tab 2 Optuna Bayesian optimizer with fast 20-trial budget
    at.slider(key="tab2_optuna_trials").set_value(20)
    at.button(key="tab2_run_optuna").click()
    at.run()
    assert not at.exception, f"Exception running Optuna in Tab 2: {at.exception}"
    updated_metric_labels = [m.label for m in at.metric]
    assert "Optuna best yield" in updated_metric_labels
