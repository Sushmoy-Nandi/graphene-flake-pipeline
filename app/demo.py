"""Interactive scientific Streamlit dashboard for the Graphene Flake Pipeline.

Inspired by ``flakedemo.uslu.tech``, this lightweight, zero-``cv2`` web app
showcases the full five-stage Aalto AScI graphene exfoliation workflow
(``Exfoliate -> Image -> Detect -> Analyse -> Improve``) across three tabs:

1. **Live Flake Inspector & Flake Gallery:** Run Contrast-GMM (fast CPU) or
   PyTorch U-Net (deep learning) on 4 bundled MIT-licensed Zenodo held-out test
   chips or uploaded microscopy frames, inspect segmentation overlays with
   Top-K Raman/AFM targeting crosshairs or relative RGB optical contrast maps,
   browse a sortable card gallery of cropped flake thumbnails, and export
   CSV/JSON catalogs.
2. **Exfoliation Yield & Recipe Optimizer ("Improve"):** Explore the
   empirically calibrated (explicitly labeled) cleanroom exfoliation log or
   upload real cleanroom CSV logs, run live 7-parameter "What-If" yield
   predictions with CV-fold epistemic uncertainty (``mean +- std``), inspect
   grouped SHAP feature importances, and run on-demand Optuna TPE Bayesian
   recipe optimization.
3. **Held-Out Benchmark & Pipeline Overview:** Dynamically loads official
   1,362-frame held-out test metrics from ``data/metadata/*.json`` and displays
   key pipeline figures.
"""

from __future__ import annotations

import hashlib
import html
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, BinaryIO, Mapping, Sequence
import urllib.parse
import urllib.request
import uuid

if sys.platform == "win32":
    # Prevent Anaconda MKL + PyTorch duplicate OpenMP runtime aborts on Windows.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Configure headless Matplotlib backend before importing pyplot.
import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.measure import find_contours
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from graphene_pipeline.analyze import (  # noqa: E402
    AnalysisConfig,
    FlakeRecord,
    classify_substrate_regime,
    extract_flakes_from_prediction,
    flakes_to_dataframe,
    rank_raman_candidates,
)
from graphene_pipeline.optimize import (  # noqa: E402
    EXFOLIATION_PARAM_SCHEMA,
    OptimizationConfig,
    OptimizationResult,
    ShapSummary,
    YieldSurrogateBundle,
    compute_shap_importance,
    fit_yield_surrogate,
    generate_simulated_exfoliation_logs,
    load_exfoliation_log_csv,
    predict_recipe_yield,
    run_bayesian_recipe_optimization,
    validate_exfoliation_log_df,
)
from graphene_pipeline.preprocessing import (  # noqa: E402
    compute_optical_contrast,
    estimate_substrate_background,
)

# ---------------------------------------------------------------------------
# Constants, Color Palette & Model Metadata
# ---------------------------------------------------------------------------

SAMPLE_CHIPS_DIR = Path(__file__).resolve().parent / "sample_chips"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_CHECKPOINTS_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
DEFAULT_METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

SUPPORTED_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
)

# Publication-consistent layer palette matching Figures 01-08 & scripts/infer.py
LAYER_COLORS: dict[int, str] = {
    1: "#E63946",  # 1L Monolayer — vivid crimson
    2: "#F59E0B",  # 2L Bilayer   — warm amber gold
    3: "#10B981",  # 3L Trilayer  — crisp emerald
    4: "#8B5CF6",  # 4L Quadlayer — electric violet
}
LAYER_BADGE_TEXT_COLORS: dict[int, str] = {
    1: "#FFFFFF",
    2: "#0F172A",
    3: "#FFFFFF",
    4: "#FFFFFF",
}
LAYER_RGB: dict[int, tuple[int, int, int]] = {
    1: (230, 57, 70),
    2: (245, 158, 11),
    3: (16, 185, 129),
    4: (139, 92, 246),
}
LAYER_SHORT_LABELS: dict[int, str] = {
    1: "1L",
    2: "2L",
    3: "3L",
    4: "4L",
}
LAYER_LONG_LABELS: dict[int, str] = {
    1: "1L Monolayer",
    2: "2L Bilayer",
    3: "3L Trilayer",
    4: "4L Quadlayer",
}

MODEL_CHECKPOINT_SPECS: dict[str, dict[str, str]] = {
    "contrast_gmm": {
        "filename": "contrast_gmm.joblib",
        "env_var": "GRAPHENE_GMM_URL",
        "display_name": "Contrast-GMM (Fast CPU)",
        "short_desc": "Physics RGB Optical Contrast + 2-Stage GMM (~0.2 s/frame on CPU)",
    },
    "unet": {
        "filename": "unet_best.pt",
        "env_var": "GRAPHENE_UNET_URL",
        "display_name": "PyTorch U-Net (Deep Learning)",
        "short_desc": "4-Level Optical-Contrast U-Net (~6–9 s/frame on CPU, cached per image)",
    },
}

_SAMPLE_CHIP_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "chip_01_blue_teal_1l.jpg": (
        "Chip 01 — Blue-Teal SiO2 · Clean 1L Monolayer",
        "blue_teal",
    ),
    "chip_02_blue_teal_multilayer.jpg": (
        "Chip 02 — Blue-Teal SiO2 · Multi-Layer (1L–4L)",
        "blue_teal",
    ),
    "chip_03_violet_purple_1l.jpg": (
        "Chip 03 — Violet-Purple SiO2 · Rank #1 1L Monolayer",
        "violet_purple",
    ),
    "chip_04_violet_purple_multilayer.jpg": (
        "Chip 04 — Violet-Purple SiO2 · Multi-Layer (1L–4L)",
        "violet_purple",
    ),
}

_SORT_OPTIONS: dict[str, str] = {
    "raman_priority": "Raman Priority",
    "area": "Area (µm²)",
    "cleanliness": "Cleanliness",
    "confidence": "Confidence",
}

_MAX_CHECKPOINT_DOWNLOAD_BYTES: int = 512 * 1024 * 1024  # 512 MiB safety cap
_DOWNLOAD_CHUNK_BYTES: int = 64 * 1024


# ---------------------------------------------------------------------------
# Pure Configuration, Sample Chip & Checkpoint Resolution Helpers
# ---------------------------------------------------------------------------


def load_app_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML experiment configuration with safe defaults if unavailable."""
    if not config_path.is_file():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return raw if isinstance(raw, dict) else {}


def load_sample_chips(sample_dir: Path = SAMPLE_CHIPS_DIR) -> list[dict[str, Any]]:
    """Discover curated bundled microscopy sample chips in ``app/sample_chips/``."""
    if not sample_dir.is_dir():
        return []
    chips: list[dict[str, Any]] = []
    for path in sorted(sample_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        if path.name in _SAMPLE_CHIP_DESCRIPTIONS:
            label, regime = _SAMPLE_CHIP_DESCRIPTIONS[path.name]
        else:
            pretty = path.stem.replace("_", " ").title()
            regime = (
                "blue_teal"
                if "blue" in path.stem.lower() or "teal" in path.stem.lower()
                else (
                    "violet_purple"
                    if "violet" in path.stem.lower() or "purple" in path.stem.lower()
                    else "unknown"
                )
            )
            label = pretty
        chips.append(
            {
                "id": path.stem,
                "filename": path.name,
                "label": label,
                "expected_regime": regime,
                "path": path,
            }
        )
    return chips


def load_rgb_image(source: str | Path | bytes | BinaryIO) -> np.ndarray:
    """Safely load an RGB microscopy image as contiguous ``(H, W, 3)`` ``uint8``.

    Always opens images inside a deterministic ``with Image.open(...) as im:``
    context manager and never touches ``cv2``.
    """
    if isinstance(source, (str, Path)):
        with Image.open(source) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            return np.ascontiguousarray(np.array(rgb, dtype=np.uint8, copy=True))

    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = io.BytesIO(bytes(source))
        with Image.open(buf) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            return np.ascontiguousarray(np.array(rgb, dtype=np.uint8, copy=True))

    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        with Image.open(source) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            return np.ascontiguousarray(np.array(rgb, dtype=np.uint8, copy=True))

    raise TypeError(
        f"Unsupported image source type: {type(source).__name__}."
    )


def validate_checkpoint_url(url: str) -> str:
    """Validate that a remote checkpoint URL strictly uses ``https://``."""
    if not isinstance(url, str):
        raise ValueError(f"Checkpoint URL must be a string, got {type(url).__name__}.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Checkpoint URL must not be empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Checkpoint URL contains illegal whitespace or control chars.")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError(
            f"Only 'https://' checkpoint URLs are permitted, got scheme {parsed.scheme!r}."
        )
    if not parsed.netloc:
        raise ValueError(f"Checkpoint URL is missing a valid host: {cleaned!r}.")
    return cleaned


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce ``https://`` on every HTTP redirect hop during checkpoint fetch."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_checkpoint_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _select_writable_cache_dir(cache_dir: Path | None) -> Path:
    """Choose a writable checkpoint cache directory, falling back to tempdir."""
    candidates = (
        [Path(cache_dir)]
        if cache_dir is not None
        else [
            PROJECT_ROOT / ".cache" / "checkpoints",
            Path(tempfile.gettempdir()) / "graphene_flake_pipeline_checkpoints",
        ]
    )
    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".write_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError as exc:
            last_exc = exc
            continue
    raise PermissionError(
        f"Unable to create a writable checkpoint cache directory: {last_exc}"
    )


def resolve_checkpoint_path(
    model_key: str,
    *,
    checkpoints_dir: Path | None = None,
    cache_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    download_timeout_s: float = 30.0,
) -> Path | None:
    """Resolve a model checkpoint locally or via safe ``https://`` env-var download.

    Resolution order:
    1. Local ``<checkpoints_dir>/<filename>`` (default ``outputs/checkpoints/``).
    2. Optional environment variable (``GRAPHENE_GMM_URL`` / ``GRAPHENE_UNET_URL``):
       validates strict ``https://`` scheme, streams into a local cache directory
       with an atomic ``.part`` -> final rename, and returns the cached path.
    3. If neither local checkpoint nor env var is available, returns ``None``
       cleanly so the UI can show a helpful setup hint instead of crashing.
    """
    if model_key not in MODEL_CHECKPOINT_SPECS:
        raise ValueError(
            f"Unknown model_key {model_key!r}; expected one of "
            f"{sorted(MODEL_CHECKPOINT_SPECS)}."
        )

    spec = MODEL_CHECKPOINT_SPECS[model_key]
    ckpt_dir = DEFAULT_CHECKPOINTS_DIR if checkpoints_dir is None else Path(checkpoints_dir)
    local_path = ckpt_dir / spec["filename"]
    if local_path.is_file() and local_path.stat().st_size > 0:
        return local_path

    env_map = os.environ if env is None else env
    raw_url = env_map.get(spec["env_var"], "")
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None

    safe_url = validate_checkpoint_url(raw_url)
    url_hash = hashlib.sha256(safe_url.encode("utf-8")).hexdigest()[:12]
    stem = Path(spec["filename"]).stem
    suffix = Path(spec["filename"]).suffix
    target_dir = _select_writable_cache_dir(cache_dir)
    dest_path = target_dir / f"{stem}_{url_hash}{suffix}"
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path

    part_path = target_dir / f"{dest_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    request = urllib.request.Request(
        safe_url,
        headers={"User-Agent": "graphene-flake-pipeline-demo/1.0"},
    )
    total_bytes = 0
    try:
        with opener.open(request, timeout=float(download_timeout_s)) as response:
            with part_path.open("wb") as out_fh:
                while True:
                    chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_CHECKPOINT_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"Checkpoint download exceeded safety limit "
                            f"({_MAX_CHECKPOINT_DOWNLOAD_BYTES} bytes)."
                        )
                    out_fh.write(chunk)
        if total_bytes == 0:
            raise ValueError(f"Downloaded checkpoint from {safe_url} is empty.")
        os.replace(part_path, dest_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    return dest_path


# ---------------------------------------------------------------------------
# Pure Flake Filtering, Cropping, Rendering & Serialization Helpers
# ---------------------------------------------------------------------------


def compute_clipped_contrast(
    image_rgb: np.ndarray,
    *,
    apply_flat_field: bool = False,
    flat_field_sigma: float = 50.0,
    contrast_clip: tuple[float, float] = (-0.5, 1.0),
) -> np.ndarray:
    """Compute clipped relative RGB optical contrast without importing PyTorch."""
    contrast = compute_optical_contrast(
        image_rgb,
        apply_flat_field=apply_flat_field,
        sigma=flat_field_sigma,
    )
    arr = np.asarray(contrast, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=contrast_clip[1], neginf=contrast_clip[0])
    np.clip(arr, np.float32(contrast_clip[0]), np.float32(contrast_clip[1]), out=arr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def filter_and_sort_flakes(
    flakes: Sequence[FlakeRecord],
    *,
    target_layers: Sequence[int] | None = None,
    min_area_um2: float = 0.0,
    min_confidence: float = 0.0,
    min_cleanliness: float = 0.0,
    exclude_border: bool = False,
    sort_by: str = "raman_priority",
) -> list[FlakeRecord]:
    """Filter and deterministically sort detected flakes without mutating inputs."""
    if sort_by not in _SORT_OPTIONS:
        raise ValueError(
            f"Unsupported sort_by {sort_by!r}; expected one of {sorted(_SORT_OPTIONS)}."
        )

    allowed_layers = None if target_layers is None else {int(c) for c in target_layers}
    if allowed_layers is not None and len(allowed_layers) == 0:
        return []

    filtered: list[FlakeRecord] = []
    for flake in flakes:
        if allowed_layers is not None and flake.class_id not in allowed_layers:
            continue
        if flake.area_um2 < float(min_area_um2):
            continue
        if flake.confidence < float(min_confidence):
            continue
        if flake.cleanliness_score < float(min_cleanliness):
            continue
        if exclude_border and flake.touches_border:
            continue
        filtered.append(flake)

    if sort_by == "raman_priority":
        key_fn = lambda f: (
            -float(f.raman_priority_score),
            -float(f.cleanliness_score),
            -float(f.area_um2),
            str(f.flake_id),
        )
    elif sort_by == "area":
        key_fn = lambda f: (
            -float(f.area_um2),
            -float(f.raman_priority_score),
            str(f.flake_id),
        )
    elif sort_by == "cleanliness":
        key_fn = lambda f: (
            -float(f.cleanliness_score),
            -float(f.raman_priority_score),
            -float(f.area_um2),
            str(f.flake_id),
        )
    else:  # confidence
        key_fn = lambda f: (
            -float(f.confidence),
            -float(f.raman_priority_score),
            -float(f.area_um2),
            str(f.flake_id),
        )

    filtered.sort(key=key_fn)
    return filtered


def compute_top_k_shortlist(
    flakes: Sequence[FlakeRecord],
    *,
    analysis_cfg: AnalysisConfig,
    target_layers: Sequence[int],
    min_area_um2: float,
    min_confidence: float,
    min_cleanliness: float,
    exclude_border: bool,
    top_k: int,
) -> list[FlakeRecord]:
    """Return ranked Top-K Raman/AFM candidates respecting all active UI filters."""
    if not target_layers:
        return []
    clean_eligible = [
        f for f in flakes if float(f.cleanliness_score) >= float(min_cleanliness)
    ]
    if not clean_eligible:
        return []
    return rank_raman_candidates(
        clean_eligible,
        config=analysis_cfg,
        top_k=max(1, int(top_k)),
        target_layers=[int(c) for c in target_layers],
        min_area_um2=float(min_area_um2),
        min_confidence=float(min_confidence),
        exclude_border=bool(exclude_border),
    )


def _compute_square_crop_bounds(
    flake: FlakeRecord,
    img_h: int,
    img_w: int,
    *,
    pad_factor: float = 2.4,
    min_side_px: int = 160,
) -> tuple[int, int, int, int]:
    """Compute a clamped square crop ``(r0, r1, c0, c1)`` centered on a flake."""
    bbox_h = max(1, int(flake.bbox_r1) - int(flake.bbox_r0))
    bbox_w = max(1, int(flake.bbox_c1) - int(flake.bbox_c0))
    span = max(bbox_h, bbox_w)
    side = max(int(min_side_px), int(round(float(pad_factor) * span)))
    side = max(1, min(side, int(img_h), int(img_w)))

    r0 = int(round(float(flake.centroid_y_px) - side / 2.0))
    c0 = int(round(float(flake.centroid_x_px) - side / 2.0))
    r0 = max(0, min(r0, int(img_h) - side))
    c0 = max(0, min(c0, int(img_w) - side))
    return r0, r0 + side, c0, c0 + side


def crop_flake_thumbnail(
    image_rgb: np.ndarray,
    flake: FlakeRecord,
    *,
    pred_mask: np.ndarray | None = None,
    pad_factor: float = 2.4,
    min_side_px: int = 160,
    output_size: int = 240,
    draw_contour: bool = True,
    draw_crosshair: bool = True,
) -> np.ndarray:
    """Create a crisp square RGB ``uint8`` flake crop thumbnail using pure PIL + NumPy."""
    img = np.asarray(image_rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image_rgb must have shape (H, W, 3), got {img.shape}.")
    if output_size < 16:
        raise ValueError(f"output_size must be >= 16, got {output_size}.")

    img_h, img_w = img.shape[:2]
    r0, r1, c0, c1 = _compute_square_crop_bounds(
        flake, img_h, img_w, pad_factor=pad_factor, min_side_px=min_side_px
    )
    crop = img[r0:r1, c0:c1]
    crop_h, crop_w = crop.shape[:2]

    pil_crop = Image.fromarray(crop).resize(
        (int(output_size), int(output_size)),
        resample=Image.Resampling.LANCZOS,
    )
    draw = ImageDraw.Draw(pil_crop)
    scale_x = float(output_size) / max(float(crop_w), 1.0)
    scale_y = float(output_size) / max(float(crop_h), 1.0)
    layer_rgb = LAYER_RGB.get(int(flake.class_id), (230, 57, 70))

    if draw_contour and pred_mask is not None:
        mask_arr = np.asarray(pred_mask)
        if mask_arr.shape == (img_h, img_w):
            local_mask = np.zeros((crop_h, crop_w), dtype=bool)
            ov_r0 = max(int(flake.bbox_r0), r0)
            ov_c0 = max(int(flake.bbox_c0), c0)
            ov_r1 = min(int(flake.bbox_r1), r1)
            ov_c1 = min(int(flake.bbox_c1), c1)
            if ov_r0 < ov_r1 and ov_c0 < ov_c1:
                local_mask[
                    ov_r0 - r0 : ov_r1 - r0, ov_c0 - c0 : ov_c1 - c0
                ] = mask_arr[ov_r0:ov_r1, ov_c0:ov_c1] == int(flake.class_id)
            if np.any(local_mask):
                padded = np.pad(
                    local_mask.astype(np.float32), 1, mode="constant", constant_values=0.0
                )
                for contour in find_contours(padded, 0.5):
                    pts = [
                        ((float(pt[1]) - 1.0) * scale_x, (float(pt[0]) - 1.0) * scale_y)
                        for pt in contour
                    ]
                    if len(pts) >= 2:
                        draw.line(pts, fill=(15, 23, 42), width=3)
                        draw.line(pts, fill=layer_rgb, width=2)

    if draw_crosshair:
        cx = (float(flake.centroid_x_px) - c0) * scale_x
        cy = (float(flake.centroid_y_px) - r0) * scale_y
        gap = max(3.0, 0.025 * output_size)
        arm = max(9.0, 0.075 * output_size)
        ring_r = max(5.0, 0.040 * output_size)
        for seg in (
            [(cx - arm, cy), (cx - gap, cy)],
            [(cx + gap, cy), (cx + arm, cy)],
            [(cx, cy - arm), (cx, cy - gap)],
            [(cx, cy + gap), (cx, cy + arm)],
        ):
            draw.line(seg, fill=(15, 23, 42), width=3)
            draw.line(seg, fill=(255, 255, 255), width=1)
        draw.ellipse(
            [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
            outline=(15, 23, 42),
            width=3,
        )
        draw.ellipse(
            [cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
            outline=(255, 255, 255),
            width=1,
        )

    return np.ascontiguousarray(np.array(pil_crop, dtype=np.uint8, copy=True))


def _choose_scale_bar_um(width_px: int, pixel_size_um: float) -> int:
    """Pick a clean physical scale bar length (~10–25% of frame width)."""
    fov_um = float(width_px) * float(pixel_size_um)
    for candidate in (200, 100, 50, 25, 20, 10, 5, 2):
        if candidate <= 0.22 * fov_um:
            return candidate
    return 2


def render_segmentation_overlay(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    flakes: Sequence[FlakeRecord],
    *,
    top_k_candidates: Sequence[FlakeRecord] = (),
    alpha: float = 0.36,
    show_contours: bool = True,
    show_crosshairs: bool = True,
    pixel_size_um: float = 0.387,
    visible_layers: Sequence[int] | None = None,
) -> np.ndarray:
    """Render full-frame segmentation overlay with Top-K Raman crosshairs as RGB uint8."""
    img = np.asarray(image_rgb, dtype=np.uint8)
    mask = np.asarray(pred_mask)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image_rgb must have shape (H, W, 3), got {img.shape}.")
    if mask.ndim != 2 or mask.shape != img.shape[:2]:
        raise ValueError(
            f"pred_mask shape {mask.shape} does not match image_rgb {img.shape[:2]}."
        )

    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    allowed = (
        set(LAYER_RGB.keys())
        if visible_layers is None
        else {int(c) for c in visible_layers}
    )

    blended = img.astype(np.float32, copy=True)
    present_layers: list[int] = []
    for cid in sorted(allowed):
        if cid not in LAYER_RGB:
            continue
        cls_mask = mask == cid
        if np.any(cls_mask):
            present_layers.append(cid)
            if blend_alpha > 0.0:
                col = np.asarray(LAYER_RGB[cid], dtype=np.float32)
                blended[cls_mask] = (
                    (1.0 - blend_alpha) * blended[cls_mask] + blend_alpha * col
                )
    blended_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    img_h, img_w = img.shape[:2]
    aspect = float(img_w) / max(float(img_h), 1.0)
    fig_w = 10.4
    fig_h = max(3.6, fig_w / max(aspect, 0.5))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=135)
    try:
        fig.patch.set_facecolor("#0F172A")
        ax.imshow(blended_u8)
        ax.set_xlim(-0.5, img_w - 0.5)
        ax.set_ylim(img_h - 0.5, -0.5)
        ax.axis("off")
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

        if show_contours:
            for flake in flakes:
                if flake.class_id not in allowed:
                    continue
                r0, c0, r1, c1 = (
                    int(flake.bbox_r0),
                    int(flake.bbox_c0),
                    int(flake.bbox_r1),
                    int(flake.bbox_c1),
                )
                sub = mask[r0:r1, c0:c1] == int(flake.class_id)
                if not np.any(sub):
                    continue
                padded = np.pad(
                    sub.astype(np.float32), 1, mode="constant", constant_values=0.0
                )
                col_hex = LAYER_COLORS.get(int(flake.class_id), "#E63946")
                for contour in find_contours(padded, 0.5):
                    ys = contour[:, 0] - 1.0 + r0
                    xs = contour[:, 1] - 1.0 + c0
                    ax.plot(xs, ys, color="#0F172A", linewidth=1.8, alpha=0.55, zorder=4)
                    ax.plot(xs, ys, color=col_hex, linewidth=1.15, alpha=0.95, zorder=5)

        if show_crosshairs and top_k_candidates:
            min_dim = min(img_h, img_w)
            gap = max(5.0, 0.008 * min_dim)
            arm = max(18.0, 0.028 * min_dim)
            ring_r = max(10.0, 0.015 * min_dim)

            for idx, cand in enumerate(top_k_candidates, start=1):
                rank_num = int(cand.rank) if cand.rank is not None else idx
                cx = float(cand.centroid_x_px)
                cy = float(cand.centroid_y_px)
                for xs, ys in (
                    ([cx - arm, cx - gap], [cy, cy]),
                    ([cx + gap, cx + arm], [cy, cy]),
                    ([cx, cx], [cy - arm, cy - gap]),
                    ([cx, cx], [cy + gap, cy + arm]),
                ):
                    ax.plot(xs, ys, color="#0F172A", linewidth=3.0, zorder=8)
                    ax.plot(xs, ys, color="#FACC15", linewidth=1.5, zorder=9)
                ax.add_patch(
                    mpatches.Circle(
                        (cx, cy),
                        radius=ring_r,
                        facecolor="none",
                        edgecolor="#0F172A",
                        linewidth=2.6,
                        zorder=8,
                    )
                )
                ax.add_patch(
                    mpatches.Circle(
                        (cx, cy),
                        radius=ring_r,
                        facecolor="none",
                        edgecolor="#FACC15",
                        linewidth=1.35,
                        zorder=9,
                    )
                )
                lbl_x = cx + ring_r + 8.0
                ha = "left"
                if lbl_x > img_w * 0.86:
                    lbl_x = cx - ring_r - 8.0
                    ha = "right"
                lbl_y = max(24.0, cy - ring_r - 6.0)
                layer_tag = LAYER_SHORT_LABELS.get(int(cand.class_id), f"{cand.class_id}L")
                ax.text(
                    lbl_x,
                    lbl_y,
                    f"#{rank_num} {layer_tag} · {cand.area_um2:.0f} µm²",
                    color="#FEF9C3",
                    fontsize=8.2,
                    fontweight="bold",
                    ha=ha,
                    va="bottom",
                    zorder=11,
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor=(0.06, 0.09, 0.16, 0.86),
                        edgecolor="#FACC15",
                        linewidth=0.9,
                    ),
                )

        # Calibrated scale bar in bottom-left corner
        bar_um = _choose_scale_bar_um(img_w, pixel_size_um)
        bar_px = float(bar_um) / max(float(pixel_size_um), 1e-6)
        x0 = img_w * 0.03
        x1 = min(img_w * 0.45, x0 + bar_px)
        y_bar = img_h * 0.94
        ax.plot([x0, x1], [y_bar, y_bar], color="#0F172A", linewidth=5.4, zorder=10)
        ax.plot([x0, x1], [y_bar, y_bar], color="#FFFFFF", linewidth=2.6, zorder=11)
        ax.text(
            0.5 * (x0 + x1),
            y_bar - img_h * 0.018,
            f"{bar_um} µm",
            color="#FFFFFF",
            fontsize=8.6,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=12,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor=(0.06, 0.09, 0.16, 0.80),
                edgecolor="none",
            ),
        )

        # Compact legend pill in top-left for visible present layers
        if present_layers:
            handles = [
                mpatches.Patch(
                    facecolor=LAYER_COLORS[cid],
                    edgecolor="#0F172A",
                    label=LAYER_LONG_LABELS[cid],
                )
                for cid in present_layers
            ]
            leg = ax.legend(
                handles=handles,
                loc="upper left",
                frameon=True,
                facecolor=(0.06, 0.09, 0.16, 0.82),
                edgecolor=(1.0, 1.0, 1.0, 0.25),
                labelcolor="#F8FAFC",
                fontsize=8.2,
                borderpad=0.45,
                handlelength=1.1,
            )
            leg.set_zorder(12)

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        return np.ascontiguousarray(rgba[:, :, :3].copy())
    finally:
        plt.close(fig)


def render_contrast_heatmap(
    contrast_hwc: np.ndarray,
    *,
    vmin: float = -0.05,
    vmax: float = 0.55,
) -> plt.Figure:
    """Render a 3-panel relative RGB optical contrast figure (``C_R, C_G, C_B``)."""
    arr = np.asarray(contrast_hwc, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"contrast_hwc must have shape (H, W, 3), got {arr.shape}.")

    # Mild spatial stride downsampling for instant UI rendering on full 1920x1200 frames
    step = 2 if max(arr.shape[0], arr.shape[1]) >= 1200 else 1
    disp = arr[::step, ::step, :]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=130, constrained_layout=True)
    fig.patch.set_facecolor("white")
    channel_specs = [
        (0, r"$C_R = (I_{\mathrm{bg},R} - I_R) / I_{\mathrm{bg},R}$", "#DC2626"),
        (1, r"$C_G = (I_{\mathrm{bg},G} - I_G) / I_{\mathrm{bg},G}$", "#059669"),
        (2, r"$C_B = (I_{\mathrm{bg},B} - I_B) / I_{\mathrm{bg},B}$", "#2563EB"),
    ]
    im_handle = None
    for ax, (ch_idx, title, accent) in zip(axes, channel_specs):
        ch_data = disp[:, :, ch_idx]
        im_handle = ax.imshow(
            ch_data,
            cmap="inferno",
            vmin=float(vmin),
            vmax=float(vmax),
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=10.0, fontweight="bold", color="#0F172A", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(accent)
            spine.set_linewidth(1.4)
        p99 = float(np.percentile(ch_data, 99.0))
        med = float(np.median(ch_data))
        ax.set_xlabel(
            f"median {med:+.3f} · p99 {p99:+.3f}",
            fontsize=8.5,
            color="#334155",
            labelpad=4,
        )

    if im_handle is not None:
        cbar = fig.colorbar(
            im_handle,
            ax=axes,
            fraction=0.022,
            pad=0.02,
            shrink=0.88,
        )
        cbar.set_label(r"Relative Optical Contrast $C_c$", fontsize=9.2, color="#0F172A")
        cbar.ax.tick_params(labelsize=8.2)
    return fig


def render_shap_importance_figure(shap_summary: ShapSummary) -> plt.Figure:
    """Render grouped mean ``|SHAP|`` feature importance bar chart."""
    ranked = list(shap_summary.ranked_features)[::-1]
    vals = [float(shap_summary.mean_abs_shap[name]) for name in ranked]
    labels = [
        EXFOLIATION_PARAM_SCHEMA[name]["label"] for name in ranked
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=135, constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y_pos = np.arange(len(ranked))
    colors = [
        "#2563EB" if idx >= len(ranked) - 3 else "#64748B"
        for idx in range(len(ranked))
    ]
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="#0F172A", linewidth=0.55, height=0.66)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, color="#0F172A")
    ax.set_xlabel(r"Mean $|\mathrm{SHAP}|$ Impact on Chip Yield Score", fontsize=9.4, color="#0F172A")
    ax.set_title(
        "Grouped TreeExplainer SHAP Parameter Importance",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.grid(axis="x", linestyle="--", color="#CBD5E1", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_v = max(vals) if vals else 0.05
    ax.set_xlim(0.0, max(max_v * 1.24, 0.01))
    for bar, val in zip(bars, vals):
        ax.text(
            val + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )
    return fig


def render_whatif_comparison_figure(
    pred_mean: float,
    pred_std: float,
    baseline_mean: float,
    baseline_best: float,
) -> plt.Figure:
    """Compare live What-If recipe yield (mean +- 1 sigma) against observed baselines."""
    fig, ax = plt.subplots(figsize=(6.8, 2.55), dpi=135, constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    labels = ["Observed Mean", "Best Observed Chip", "What-If Recipe"]
    values = [float(baseline_mean), float(baseline_best), float(pred_mean)]
    errors = [0.0, 0.0, float(pred_std)]
    colors = ["#94A3B8", "#0EA5E9", "#10B981"]

    y_pos = np.arange(len(labels))
    bars = ax.barh(
        y_pos,
        values,
        xerr=errors,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        height=0.55,
        capsize=4,
        error_kw={"ecolor": "#0F172A", "elinewidth": 1.3},
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, color="#0F172A")
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel(r"Composite Monolayer Yield Score $\in [0, 1]$", fontsize=9.2, color="#0F172A")
    ax.grid(axis="x", linestyle="--", color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val, err in zip(bars, values, errors):
        lbl = f"{val:.3f} ± {err:.3f}" if err > 0.0 else f"{val:.3f}"
        ax.text(
            min(0.98, val + err + 0.02),
            bar.get_y() + bar.get_height() / 2.0,
            lbl,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )
    return fig


def render_optuna_history_figure(opt_result: OptimizationResult) -> plt.Figure:
    """Plot Optuna TPE trial-by-trial predicted yield and running best convergence."""
    hist = opt_result.trial_history
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=135, constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    trials = hist["trial_number"].to_numpy() + 1
    preds = hist["predicted_yield_mean"].to_numpy()
    running = hist["running_best_yield"].to_numpy()

    ax.scatter(
        trials,
        preds,
        s=26,
        color="#3B82F6",
        alpha=0.55,
        edgecolors="#1D4ED8",
        linewidths=0.45,
        label="TPE Trial Predicted Yield",
        zorder=3,
    )
    ax.plot(
        trials,
        running,
        color="#10B981",
        linewidth=2.3,
        label="Running Best Yield",
        zorder=5,
    )
    ax.axhline(
        opt_result.baseline_mean_yield,
        color="#64748B",
        linestyle="--",
        linewidth=1.3,
        label=f"Observed Mean ({opt_result.baseline_mean_yield:.3f})",
        zorder=2,
    )
    ax.axhline(
        opt_result.baseline_best_yield,
        color="#F59E0B",
        linestyle=":",
        linewidth=1.6,
        label=f"Best Observed ({opt_result.baseline_best_yield:.3f})",
        zorder=2,
    )
    ax.set_xlabel("Optuna TPE Trial #", fontsize=9.4, color="#0F172A")
    ax.set_ylabel("Predicted Chip Yield Score", fontsize=9.4, color="#0F172A")
    ax.set_title(
        f"Optuna TPE Convergence ({opt_result.n_trials} Trials)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.grid(True, linestyle="--", color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    return fig


def format_raman_shortlist_json(
    candidates: Sequence[FlakeRecord],
    *,
    model_name: str,
    image_id: str,
    filters: Mapping[str, Any],
) -> str:
    """Format ranked Top-K Raman candidates as strictly finite JSON (``allow_nan=False``)."""
    clean_filters: dict[str, Any] = {}
    for k, v in filters.items():
        if isinstance(v, (bool, np.bool_)):
            clean_filters[str(k)] = bool(v)
        elif isinstance(v, (int, np.integer)):
            clean_filters[str(k)] = int(v)
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite filter value for {k!r}: {v!r}.")
            clean_filters[str(k)] = fv
        elif isinstance(v, (list, tuple)):
            clean_filters[str(k)] = [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in v]
        else:
            clean_filters[str(k)] = str(v)

    payload = {
        "num_candidates": len(candidates),
        "metadata": {
            "model": str(model_name),
            "image_id": str(image_id),
            "filters": clean_filters,
        },
        "candidates": [cand.to_dict() for cand in candidates],
    }
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Safely load a JSON object if the file exists; return ``None`` otherwise."""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def build_benchmark_comparison_df(
    gmm_metrics: Mapping[str, Any] | None,
    unet_metrics: Mapping[str, Any] | None,
) -> pd.DataFrame:
    """Build official held-out test comparison DataFrame dynamically from metrics JSONs."""
    rows: list[dict[str, Any]] = []
    entries = [
        ("Contrast-GMM (2-Stage Physics Baseline)", gmm_metrics, "CPU"),
        ("PyTorch U-Net (4-Level Optical-Contrast)", unet_metrics, "Tesla T4 GPU (AMP)"),
    ]
    for label, metrics, hw_default in entries:
        if not metrics:
            continue
        test_m = metrics.get("test_metrics", {})
        pix_fg = test_m.get("pixel", {}).get("foreground_macro", {})
        flk_fg = test_m.get("flake", {}).get("foreground_macro", {})
        flk_1l = test_m.get("flake", {}).get("per_class", {}).get("1", {})
        lat = test_m.get("latency_ms", {})
        hw = str(metrics.get("device_name", hw_default))
        rows.append(
            {
                "Model": label,
                "Test Frames": int(test_m.get("pixel", {}).get("num_images", 0)),
                "FG Macro Pixel IoU": round(float(pix_fg.get("iou", 0.0)), 4),
                "FG Macro Pixel Dice": round(float(pix_fg.get("dice", 0.0)), 4),
                "FG Macro Flake F1": round(float(flk_fg.get("f1", 0.0)), 4),
                "FG Macro Flake Prec": round(float(flk_fg.get("precision", 0.0)), 4),
                "FG Macro Flake Rec": round(float(flk_fg.get("recall", 0.0)), 4),
                "FG Macro PR-AUC": round(float(flk_fg.get("pr_auc", 0.0)), 4),
                "1L Flake F1": round(float(flk_1l.get("f1", 0.0)), 4),
                "1L PR-AUC": round(float(flk_1l.get("pr_auc", 0.0)), 4),
                "Mean Latency (ms)": round(float(lat.get("mean", 0.0)), 1),
                "Benchmark Hardware": hw,
            }
        )
    return pd.DataFrame(rows)


def build_per_layer_benchmark_df(
    gmm_metrics: Mapping[str, Any] | None,
    unet_metrics: Mapping[str, Any] | None,
) -> pd.DataFrame:
    """Build per-layer (1L–4L) held-out test metrics comparison table."""
    rows: list[dict[str, Any]] = []
    for cid in ("1", "2", "3", "4"):
        gmm_cls = (
            (gmm_metrics or {})
            .get("test_metrics", {})
            .get("flake", {})
            .get("per_class", {})
            .get(cid, {})
        )
        unet_cls = (
            (unet_metrics or {})
            .get("test_metrics", {})
            .get("flake", {})
            .get("per_class", {})
            .get(cid, {})
        )
        if not gmm_cls and not unet_cls:
            continue
        rows.append(
            {
                "Layer": LAYER_LONG_LABELS[int(cid)],
                "GT Flakes": int(gmm_cls.get("gt_flakes", unet_cls.get("gt_flakes", 0))),
                "GMM Flake F1": round(float(gmm_cls.get("f1", 0.0)), 4) if gmm_cls else None,
                "GMM PR-AUC": round(float(gmm_cls.get("pr_auc", 0.0)), 4) if gmm_cls else None,
                "U-Net Flake F1": round(float(unet_cls.get("f1", 0.0)), 4) if unet_cls else None,
                "U-Net PR-AUC": round(float(unet_cls.get("pr_auc", 0.0)), 4) if unet_cls else None,
                "U-Net Recall": round(float(unet_cls.get("recall", 0.0)), 4) if unet_cls else None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Streamlit UI Runtime (Imported lazily inside main / cached helpers)
# ---------------------------------------------------------------------------


def _stretch_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Return warning-free full-width kwargs across Streamlit 1.35–1.51+."""
    try:
        params = inspect.signature(widget_fn).parameters
        if "width" in params and params["width"].default in ("content", "stretch"):
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def _inject_custom_css(st: Any) -> None:
    """Inject subtle, theme-friendly scientific styling inspired by flakedemo."""
    st.markdown(
        """
        <style>
        .gf-hero {
            padding: 1.05rem 1.35rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: linear-gradient(
                135deg,
                rgba(15, 23, 42, 0.06) 0%,
                rgba(37, 99, 235, 0.08) 55%,
                rgba(16, 185, 129, 0.07) 100%
            );
            margin-bottom: 0.9rem;
        }
        .gf-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .gf-hero-sub {
            font-size: 0.92rem;
            opacity: 0.85;
            margin: 0 0 0.55rem 0;
        }
        .gf-stage-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .gf-stage-pill {
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            border: 1px solid rgba(37, 99, 235, 0.35);
            background: rgba(37, 99, 235, 0.10);
        }
        .gf-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            align-items: center;
            margin: 0.35rem 0 0.45rem 0;
        }
        .gf-layer-badge {
            display: inline-block;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .gf-rank-badge {
            display: inline-block;
            padding: 0.14rem 0.50rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            background: #FEF08A;
            color: #713F12;
            border: 1px solid #CA8A04;
        }
        .gf-check-badge {
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 6px;
            font-size: 0.73rem;
            font-weight: 600;
            border: 1px solid rgba(100, 116, 139, 0.38);
            background: rgba(100, 116, 139, 0.12);
        }
        .gf-card-meta {
            font-size: 0.81rem;
            line-height: 1.42;
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner(st: Any) -> None:
    """Render top scientific workflow header."""
    st.markdown(
        """
        <div class="gf-hero">
          <div class="gf-hero-title">Graphene Flake Optical Inspector &amp; Cleanroom Yield Optimizer</div>
          <div class="gf-hero-sub">
            Automated SiO<sub>2</sub>/Si optical microscopy flake segmentation (1L–4L),
            Raman/AFM candidate prioritization, and cleanroom exfoliation recipe optimization.
          </div>
          <div class="gf-stage-strip">
            <span class="gf-stage-pill">1. Exfoliate</span><span>→</span>
            <span class="gf-stage-pill">2. Image</span><span>→</span>
            <span class="gf-stage-pill">3. Detect (GMM / U-Net)</span><span>→</span>
            <span class="gf-stage-pill">4. Analyse (Raman/AFM)</span><span>→</span>
            <span class="gf-stage-pill">5. Improve (SHAP + Optuna)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_cached_loaders(st: Any) -> dict[str, Any]:
    """Create Streamlit-cached model, inference, and surrogate helpers."""

    @st.cache_resource(show_spinner="Loading Contrast-GMM detector...")
    def load_gmm_detector(checkpoint_path_str: str) -> Any:
        from graphene_pipeline.models.contrast_gmm import ContrastGMMDetector

        return ContrastGMMDetector.load(Path(checkpoint_path_str))

    @st.cache_resource(show_spinner="Loading PyTorch U-Net checkpoint...")
    def load_unet_model(checkpoint_path_str: str) -> tuple[Any, dict[str, Any]]:
        import torch
        from graphene_pipeline.models.unet import load_unet_checkpoint

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, meta = load_unet_checkpoint(Path(checkpoint_path_str), map_location=device)
        return (model, str(device)), meta

    @st.cache_data(show_spinner="Running flake detection & characterization...")
    def run_single_image_inference(
        image_sha256: str,
        image_bytes: bytes,
        image_id: str,
        model_key: str,
        checkpoint_path_str: str,
        checkpoint_mtime_ns: int,
        cfg_json: str,
    ) -> dict[str, Any]:
        del image_sha256, checkpoint_mtime_ns  # Explicit cache key arguments
        cfg = json.loads(cfg_json)
        analysis_cfg = AnalysisConfig.from_dict(cfg)
        prep_cfg = cfg.get("preprocessing", {}) or {}
        train_cfg = cfg.get("training", {}) or {}
        data_cfg = cfg.get("data", {}) or {}

        img_rgb = load_rgb_image(image_bytes)
        bg_rgb = estimate_substrate_background(img_rgb)
        substrate_regime = classify_substrate_regime(bg_rgb)
        contrast_clip_raw = train_cfg.get("contrast_clip", [-0.5, 1.0])
        contrast_clip = (float(contrast_clip_raw[0]), float(contrast_clip_raw[1]))

        t0 = time.perf_counter()
        if model_key == "contrast_gmm":
            detector = load_gmm_detector(checkpoint_path_str)
            res = detector.predict(img_rgb)
            contrast_hwc = compute_clipped_contrast(
                img_rgb,
                apply_flat_field=bool(detector.config.apply_flat_field),
                flat_field_sigma=float(detector.config.flat_field_sigma),
                contrast_clip=contrast_clip,
            )
            flakes = extract_flakes_from_prediction(
                img_rgb,
                contrast_hwc,
                res["pred_mask"],
                image_id=image_id,
                model_name="contrast_gmm",
                config=analysis_cfg,
                pred_instances=res["pred_instances"],
            )
            pred_mask = np.ascontiguousarray(res["pred_mask"], dtype=np.uint8)
            model_latency_ms = float(res["latency_ms"])
        else:
            import torch
            from graphene_pipeline.models.unet import predict_full_image

            (model, device_str), _meta = load_unet_model(checkpoint_path_str)
            device = torch.device(device_str)
            contrast_hwc = compute_clipped_contrast(
                img_rgb,
                apply_flat_field=bool(prep_cfg.get("flat_field_correction", False)),
                flat_field_sigma=float(prep_cfg.get("flat_field_sigma", 50.0)),
                contrast_clip=contrast_clip,
            )
            res = predict_full_image(
                model,
                contrast_hwc,
                patch_size=int(data_cfg.get("patch_size", 256)),
                stride=int(train_cfg.get("eval_stride", 192)),
                batch_size=int(train_cfg.get("eval_batch_size", 16)),
                device=device,
                use_amp=bool(train_cfg.get("use_amp", True)) and device.type == "cuda",
                min_area_px=int(analysis_cfg.min_area_px),
            )
            flakes = extract_flakes_from_prediction(
                img_rgb,
                contrast_hwc,
                res["pred_mask"],
                image_id=image_id,
                model_name="unet",
                config=analysis_cfg,
                prob_map=res["prob_map"],
            )
            pred_mask = np.ascontiguousarray(res["pred_mask"], dtype=np.uint8)
            model_latency_ms = float(res["latency_ms"])

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "image_rgb": img_rgb,
            "contrast_hwc": contrast_hwc,
            "pred_mask": pred_mask,
            "flakes": flakes,
            "bg_rgb": [float(x) for x in bg_rgb],
            "substrate_regime": substrate_regime,
            "model_latency_ms": model_latency_ms,
            "total_latency_ms": total_ms,
            "pixel_size_um": float(analysis_cfg.pixel_size_um),
        }

    @st.cache_data(show_spinner="Loading exfoliation logs...")
    def load_default_exfoliation_logs(cfg_json: str, csv_mtime_ns: int) -> pd.DataFrame:
        del csv_mtime_ns
        cfg = json.loads(cfg_json)
        opt_cfg = OptimizationConfig.from_dict(cfg)
        sim_csv = DEFAULT_METADATA_DIR / "simulated_exfoliation_logs.csv"
        if sim_csv.is_file():
            try:
                return load_exfoliation_log_csv(sim_csv)
            except Exception:
                pass
        cal_paths = [
            p
            for p in (
                DEFAULT_METADATA_DIR / "train_flake_contrast_stats.csv",
                PROJECT_ROOT / "outputs" / "catalogs" / "flake_catalog_contrast_gmm.csv",
            )
            if p.is_file()
        ]
        return generate_simulated_exfoliation_logs(
            config=opt_cfg,
            calibration_csv=cal_paths if cal_paths else None,
        )

    @st.cache_data(show_spinner="Fitting 5-fold CV yield surrogate & SHAP explainer...")
    def fit_surrogate_and_shap_cached(
        csv_sha256: str,
        csv_payload: str,
        cfg_json: str,
    ) -> tuple[YieldSurrogateBundle, ShapSummary]:
        del csv_sha256
        cfg = json.loads(cfg_json)
        opt_cfg = OptimizationConfig.from_dict(cfg)
        df = validate_exfoliation_log_df(
            pd.read_csv(
                io.StringIO(csv_payload),
                dtype={"chip_id": str, "data_source": str},
            )
        )
        effective_folds = min(opt_cfg.cv_folds, max(2, len(df)))
        if effective_folds != opt_cfg.cv_folds:
            opt_cfg = OptimizationConfig(**{**opt_cfg.to_dict(), "cv_folds": effective_folds})
        surrogate = fit_yield_surrogate(df, config=opt_cfg)
        shap_summary = compute_shap_importance(surrogate, df)
        return surrogate, shap_summary

    return {
        "run_single_image_inference": run_single_image_inference,
        "load_default_exfoliation_logs": load_default_exfoliation_logs,
        "fit_surrogate_and_shap_cached": fit_surrogate_and_shap_cached,
    }


def sanitize_image_id(raw_name: str | None, *, default: str = "uploaded_chip") -> str:
    """Extract a safe filename stem independent of Windows/POSIX path separators."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return default
    # Strip both POSIX '/' and Windows '\' separators even on Linux containers.
    leaf = re.split(r"[/\\]+", raw_name.strip())[-1]
    stem = Path(leaf).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned[:80] if cleaned else default


def _render_missing_checkpoint_hint(st: Any, model_key: str) -> None:
    """Display a clear, non-crashing setup guide when a checkpoint is unavailable."""
    spec = MODEL_CHECKPOINT_SPECS[model_key]
    st.warning(
        f"**Checkpoint not found for {spec['display_name']}.**\n\n"
        f"Expected local file: `outputs/checkpoints/{spec['filename']}` "
        f"(or set environment variable `{spec['env_var']}` to an `https://` URL)."
    )
    with st.expander("How to provide model checkpoints (Local / Docker / HF Spaces)"):
        st.markdown(
            f"""
            1. **Local training / evaluation:** place `{spec['filename']}` in `outputs/checkpoints/`.
            2. **Cloud / Hugging Face Spaces / Docker:** set `{spec['env_var']}` to a public
               `https://` GitHub Release or Hugging Face Hub URL — the app will safely stream
               and cache it automatically on first use.
            """
        )


def _render_tab1_inspector(
    st: Any,
    *,
    cfg: dict[str, Any],
    cfg_json: str,
    analysis_cfg: AnalysisConfig,
    loaders: dict[str, Any],
) -> None:
    """Render Tab 1: Live Flake Inspector & flakedemo-style Filterable Flake Gallery."""
    sample_chips = load_sample_chips()

    # Sidebar controls scoped cleanly to the Live Flake Inspector
    st.sidebar.header("Flake Inspector Controls")
    source_mode = st.sidebar.radio(
        "Microscopy Image Source",
        options=["Bundled Sample Chips", "Upload Microscopy Image"],
        index=0,
        key="tab1_source_mode",
    )

    image_bytes: bytes | None = None
    image_id: str = "uploaded_chip"
    selected_chip_info: dict[str, Any] | None = None

    if source_mode == "Bundled Sample Chips":
        if not sample_chips:
            st.error("No bundled sample chips found in `app/sample_chips/`.")
            return
        chip_labels = [c["label"] for c in sample_chips]
        default_chip_idx = 2 if len(chip_labels) >= 3 else 0
        chosen_label = st.sidebar.selectbox(
            "Select Held-Out Zenodo Chip",
            options=chip_labels,
            index=default_chip_idx,
            key="tab1_chip_select",
        )
        selected_chip_info = next(c for c in sample_chips if c["label"] == chosen_label)
        image_bytes = Path(selected_chip_info["path"]).read_bytes()
        image_id = str(selected_chip_info["id"])
    else:
        uploaded = st.sidebar.file_uploader(
            "Upload Optical Microscopy Frame",
            type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
            key="tab1_file_upload",
            help="20x bright-field SiO2/Si graphene microscopy image (RGB).",
        )
        if uploaded is None:
            st.info(
                "Upload a `.jpg`, `.png`, or `.tif` optical microscopy image in the "
                "sidebar, or switch to **Bundled Sample Chips** for instant inspection."
            )
            return
        image_bytes = uploaded.getvalue()
        image_id = sanitize_image_id(uploaded.name)

    model_keys = ["contrast_gmm", "unet"]
    model_key = st.sidebar.radio(
        "Detection Model",
        options=model_keys,
        format_func=lambda k: MODEL_CHECKPOINT_SPECS[k]["display_name"],
        index=0,
        key="tab1_model_key",
        help=(
            "Contrast-GMM runs in ~0.2 s on CPU. PyTorch U-Net takes ~6–9 s on CPU "
            "per new image and is cached for instant re-filtering."
        ),
    )
    st.sidebar.caption(MODEL_CHECKPOINT_SPECS[model_key]["short_desc"])

    st.sidebar.divider()
    st.sidebar.subheader("Flake & Raman Filters")
    target_layers = st.sidebar.multiselect(
        "Target Layers",
        options=[1, 2, 3, 4],
        default=[1, 2, 3, 4],
        format_func=lambda c: LAYER_LONG_LABELS[c],
        key="tab1_target_layers",
    )
    min_area_um2 = st.sidebar.slider(
        "Minimum Area (µm²)",
        min_value=0.0,
        max_value=500.0,
        value=float(analysis_cfg.min_flake_area_um2),
        step=10.0,
        key="tab1_min_area",
    )
    min_confidence = st.sidebar.slider(
        "Minimum Confidence",
        min_value=0.0,
        max_value=1.0,
        value=float(analysis_cfg.min_confidence),
        step=0.05,
        key="tab1_min_conf",
    )
    min_cleanliness = st.sidebar.slider(
        "Minimum Cleanliness",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        key="tab1_min_clean",
    )
    exclude_border = st.sidebar.checkbox(
        "Exclude Border-Clipped Flakes",
        value=bool(analysis_cfg.exclude_border_flakes),
        key="tab1_exclude_border",
    )
    top_k = st.sidebar.slider(
        "Top-K Raman/AFM Shortlist",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        key="tab1_top_k",
    )
    overlay_alpha = st.sidebar.slider(
        "Overlay Mask Opacity",
        min_value=0.0,
        max_value=0.80,
        value=0.35,
        step=0.05,
        key="tab1_overlay_alpha",
    )

    # Resolve checkpoint safely before running inference
    try:
        ckpt_path = resolve_checkpoint_path(model_key)
    except Exception as exc:
        st.error(f"Checkpoint resolution failed for `{model_key}`: {exc}")
        return

    if ckpt_path is None:
        _render_missing_checkpoint_hint(st, model_key)
        # Still show the raw microscopy frame so the user gets immediate visual feedback
        try:
            raw_rgb = load_rgb_image(image_bytes)
        except Exception as exc:
            st.error(
                f"Could not decode the uploaded microscopy image `{image_id}`: {exc}. "
                "Please upload a valid RGB `.jpg`, `.png`, `.tif`, or `.bmp` image."
            )
            return
        st.image(
            raw_rgb,
            caption=f"Input Microscopy Frame — {image_id} ({raw_rgb.shape[1]}×{raw_rgb.shape[0]} px)",
            **_stretch_kwargs(st.image),
        )
        return

    image_sha = hashlib.sha256(image_bytes).hexdigest()
    ckpt_mtime_ns = int(ckpt_path.stat().st_mtime_ns)
    try:
        result = loaders["run_single_image_inference"](
            image_sha256=image_sha,
            image_bytes=image_bytes,
            image_id=image_id,
            model_key=model_key,
            checkpoint_path_str=str(ckpt_path),
            checkpoint_mtime_ns=ckpt_mtime_ns,
            cfg_json=cfg_json,
        )
    except Exception as exc:
        st.error(
            f"Unable to process microscopy image `{image_id}`: {exc}. "
            "Verify the file is a readable, non-corrupted image."
        )
        return

    img_rgb: np.ndarray = result["image_rgb"]
    contrast_hwc: np.ndarray = result["contrast_hwc"]
    pred_mask: np.ndarray = result["pred_mask"]
    all_flakes: list[FlakeRecord] = result["flakes"]
    bg_rgb: list[float] = result["bg_rgb"]
    substrate_regime: str = result["substrate_regime"]
    latency_ms: float = float(result["model_latency_ms"])
    pixel_size_um: float = float(result["pixel_size_um"])

    top_k_candidates = compute_top_k_shortlist(
        all_flakes,
        analysis_cfg=analysis_cfg,
        target_layers=target_layers,
        min_area_um2=min_area_um2,
        min_confidence=min_confidence,
        min_cleanliness=min_cleanliness,
        exclude_border=exclude_border,
        top_k=top_k,
    )
    rank_by_flake_id: dict[str, int] = {
        c.flake_id: int(c.rank)
        for c in top_k_candidates
        if c.rank is not None
    }

    # Top KPI Strip
    regime_label = (
        "Blue-Teal SiO₂" if substrate_regime == "blue_teal" else "Violet-Purple SiO₂"
    )
    n_1l_total = sum(1 for f in all_flakes if f.class_id == 1)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Substrate Regime",
        regime_label,
        help=f"Estimated bare SiO2 median RGB = ({bg_rgb[0]:.0f}, {bg_rgb[1]:.0f}, {bg_rgb[2]:.0f})",
    )
    k2.metric("Total Detected Flakes", f"{len(all_flakes)}", delta=f"{n_1l_total} monolayer (1L)")

    # Sort choice placed above gallery, computed before KPI so count is exact
    filtered_default = filter_and_sort_flakes(
        all_flakes,
        target_layers=target_layers,
        min_area_um2=min_area_um2,
        min_confidence=min_confidence,
        min_cleanliness=min_cleanliness,
        exclude_border=exclude_border,
        sort_by="raman_priority",
    )
    k3.metric("Matching Filtered Flakes", f"{len(filtered_default)}")
    k4.metric("Top-K Raman Candidates", f"{len(top_k_candidates)} / {top_k}")
    k5.metric("Inference Latency", f"{latency_ms:.0f} ms")

    # Interactive Full-Frame Inspection View
    view_mode = st.radio(
        "Inspection View",
        options=[
            "Segmentation Overlay + Raman Crosshairs",
            "Side-by-Side Original vs Overlay",
            "Relative Optical Contrast Map (C_R, C_G, C_B)",
        ],
        horizontal=True,
        key="tab1_view_mode",
    )

    if view_mode == "Segmentation Overlay + Raman Crosshairs":
        overlay_rgb = render_segmentation_overlay(
            img_rgb,
            pred_mask,
            filtered_default,
            top_k_candidates=top_k_candidates,
            alpha=overlay_alpha,
            show_contours=True,
            show_crosshairs=True,
            pixel_size_um=pixel_size_um,
            visible_layers=target_layers,
        )
        st.image(
            overlay_rgb,
            caption=(
                f"{image_id} · {MODEL_CHECKPOINT_SPECS[model_key]['display_name']} · "
                f"Background RGB ({bg_rgb[0]:.0f}, {bg_rgb[1]:.0f}, {bg_rgb[2]:.0f})"
            ),
            **_stretch_kwargs(st.image),
        )
    elif view_mode == "Side-by-Side Original vs Overlay":
        overlay_rgb = render_segmentation_overlay(
            img_rgb,
            pred_mask,
            filtered_default,
            top_k_candidates=top_k_candidates,
            alpha=overlay_alpha,
            show_contours=True,
            show_crosshairs=True,
            pixel_size_um=pixel_size_um,
            visible_layers=target_layers,
        )
        col_orig, col_ov = st.columns(2)
        with col_orig:
            st.image(img_rgb, caption=f"Original Bright-Field ({image_id})", **_stretch_kwargs(st.image))
        with col_ov:
            st.image(overlay_rgb, caption="Segmentation Overlay + Top-K Crosshairs", **_stretch_kwargs(st.image))
    else:
        fig_contrast = render_contrast_heatmap(contrast_hwc)
        try:
            st.pyplot(fig_contrast, **_stretch_kwargs(st.pyplot))
        finally:
            plt.close(fig_contrast)

    # flakedemo-style Filterable & Sortable Flake Gallery
    st.divider()
    gal_head_l, gal_head_r = st.columns([3, 1.4])
    with gal_head_l:
        st.subheader("Flake Gallery")
        st.caption(
            "Cropped flake thumbnails centered on each detected crystal with layer contour "
            "and Raman laser reticle. Adjust sidebar sliders to filter in real time."
        )
    with gal_head_r:
        sort_by = st.selectbox(
            "Sort Gallery By",
            options=list(_SORT_OPTIONS.keys()),
            format_func=lambda k: _SORT_OPTIONS[k],
            index=0,
            key="tab1_gallery_sort",
        )

    gallery_flakes = filter_and_sort_flakes(
        all_flakes,
        target_layers=target_layers,
        min_area_um2=min_area_um2,
        min_confidence=min_confidence,
        min_cleanliness=min_cleanliness,
        exclude_border=exclude_border,
        sort_by=sort_by,
    )

    if not gallery_flakes:
        st.info(
            "No flakes match the current sidebar filters. Try lowering **Minimum Area**, "
            "**Minimum Cleanliness**, or enabling additional **Target Layers**."
        )
    else:
        max_cards = 24
        display_flakes = gallery_flakes[:max_cards]
        if len(gallery_flakes) > max_cards:
            st.caption(
                f"Showing top {max_cards} of {len(gallery_flakes)} matching flakes "
                "(all matching flakes are included in the table & CSV export below)."
            )

        n_cols = 3
        for row_start in range(0, len(display_flakes), n_cols):
            cols = st.columns(n_cols)
            for col_idx, flake in enumerate(display_flakes[row_start : row_start + n_cols]):
                with cols[col_idx]:
                    with st.container(border=True):
                        thumb = crop_flake_thumbnail(
                            img_rgb,
                            flake,
                            pred_mask=pred_mask,
                            output_size=240,
                            draw_contour=True,
                            draw_crosshair=True,
                        )
                        st.image(thumb, **_stretch_kwargs(st.image))

                        layer_bg = LAYER_COLORS.get(flake.class_id, "#E63946")
                        layer_fg = LAYER_BADGE_TEXT_COLORS.get(flake.class_id, "#FFFFFF")
                        layer_tag = html.escape(
                            LAYER_LONG_LABELS.get(flake.class_id, f"{flake.class_id}L")
                        )
                        rank_num = rank_by_flake_id.get(flake.flake_id)
                        rank_html = (
                            f'<span class="gf-rank-badge">Top #{rank_num}</span>'
                            if rank_num is not None
                            else ""
                        )
                        check_html = (
                            f'<span class="gf-check-badge">'
                            f'{html.escape(flake.recommended_check)}</span>'
                        )
                        st.markdown(
                            f'<div class="gf-badge-row">'
                            f'<span class="gf-layer-badge" '
                            f'style="background:{layer_bg};color:{layer_fg};">{layer_tag}</span>'
                            f"{rank_html}{check_html}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f'<div class="gf-card-meta">'
                            f"<b>Area:</b> {flake.area_um2:.1f} µm² "
                            f"({flake.major_axis_um:.1f} × {flake.minor_axis_um:.1f} µm)<br/>"
                            f"<b>Priority:</b> {flake.raman_priority_score:.3f} · "
                            f"<b>Conf:</b> {flake.confidence:.2f} · "
                            f"<b>Solidity:</b> {flake.solidity:.2f}<br/>"
                            f"<b>Centroid:</b> ({flake.centroid_x_px:.0f}, {flake.centroid_y_px:.0f}) px"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.progress(
                            float(np.clip(flake.cleanliness_score, 0.0, 1.0)),
                            text=f"Cleanliness {flake.cleanliness_score:.2f}",
                        )

    # Full Flake Table & Exports
    st.divider()
    st.subheader("Characterized Flake Catalog & Exports")
    catalog_df = flakes_to_dataframe(gallery_flakes)
    if not catalog_df.empty:
        summary_cols = [
            "flake_id",
            "layer_label",
            "area_um2",
            "major_axis_um",
            "minor_axis_um",
            "cleanliness_score",
            "confidence",
            "solidity",
            "raman_priority_score",
            "recommended_check",
            "touches_border",
        ]
        st.dataframe(
            catalog_df[[c for c in summary_cols if c in catalog_df.columns]],
            hide_index=True,
            **_stretch_kwargs(st.dataframe),
        )
    else:
        st.caption("No matching flakes to display in table.")

    dl_col1, dl_col2 = st.columns(2)
    csv_bytes = catalog_df.to_csv(index=False).encode("utf-8")
    shortlist_json = format_raman_shortlist_json(
        top_k_candidates,
        model_name=model_key,
        image_id=image_id,
        filters={
            "target_layers": list(target_layers),
            "min_area_um2": min_area_um2,
            "min_confidence": min_confidence,
            "min_cleanliness": min_cleanliness,
            "exclude_border_flakes": exclude_border,
            "top_k": top_k,
        },
    )
    with dl_col1:
        st.download_button(
            label="Download Filtered Flake Catalog (CSV)",
            data=csv_bytes,
            file_name=f"{image_id}_{model_key}_flakes.csv",
            mime="text/csv",
            key="tab1_dl_csv",
            **_stretch_kwargs(st.download_button),
        )
    with dl_col2:
        st.download_button(
            label="Download Top-K Raman Shortlist (JSON)",
            data=shortlist_json.encode("utf-8"),
            file_name=f"{image_id}_{model_key}_top{top_k}_raman.json",
            mime="application/json",
            key="tab1_dl_json",
            **_stretch_kwargs(st.download_button),
        )


def _render_tab2_optimizer(
    st: Any,
    *,
    cfg: dict[str, Any],
    cfg_json: str,
    loaders: dict[str, Any],
) -> None:
    """Render Tab 2: Exfoliation Yield & Recipe Optimizer ('Improve' stage)."""
    st.subheader("Exfoliation Parameter-to-Yield Optimizer (\"Improve\" Stage)")

    sim_csv_path = DEFAULT_METADATA_DIR / "simulated_exfoliation_logs.csv"
    csv_mtime_ns = int(sim_csv_path.stat().st_mtime_ns) if sim_csv_path.is_file() else 0
    default_df = loaders["load_default_exfoliation_logs"](cfg_json, csv_mtime_ns)

    up_col, tmpl_col = st.columns([2.4, 1.0])
    with up_col:
        uploaded_csv = st.file_uploader(
            "Upload Real Cleanroom Exfoliation Log (CSV, optional)",
            type=["csv"],
            key="tab2_cleanroom_csv",
            help=(
                "Drop-in schema: requires chip_id, all 7 cleanroom parameters "
                "(tape_type, substrate_cleaning, bake_temp_c, bake_time_min, "
                "peel_speed_mm_s, contact_pressure_n, humidity_pct), and yield_score."
            ),
        )
    with tmpl_col:
        st.write("")
        st.download_button(
            label="Download Schema / Active CSV",
            data=default_df.to_csv(index=False).encode("utf-8"),
            file_name="cleanroom_exfoliation_log_template.csv",
            mime="text/csv",
            key="tab2_dl_template",
            **_stretch_kwargs(st.download_button),
        )

    active_df = default_df
    using_uploaded = False
    if uploaded_csv is not None:
        try:
            raw_uploaded = pd.read_csv(
                io.BytesIO(uploaded_csv.getvalue()),
                dtype={"chip_id": str, "data_source": str},
            )
            active_df = validate_exfoliation_log_df(raw_uploaded)
            if len(active_df) < 4:
                raise ValueError(
                    f"Uploaded CSV has only {len(active_df)} chip(s); please supply at "
                    "least 4 chips for cross-validated surrogate fitting."
                )
            using_uploaded = True
        except Exception as exc:
            st.error(
                f"**Uploaded CSV validation failed:** {exc}\n\n"
                "Falling back to the default empirically calibrated dataset."
            )
            active_df = default_df

    csv_payload = active_df.to_csv(index=False)
    csv_sha = hashlib.sha256(csv_payload.encode("utf-8")).hexdigest()
    surrogate, shap_summary = loaders["fit_surrogate_and_shap_cached"](
        csv_sha256=csv_sha,
        csv_payload=csv_payload,
        cfg_json=cfg_json,
    )

    # Prominent scientific honesty notice whenever simulated data is active
    if surrogate.is_simulated_data:
        st.info(
            "**Scientific Transparency Notice (Simulated Cleanroom Logs):** "
            "The open-source Zenodo 2DMatGMM dataset (`10.5281/zenodo.8042835`) provides "
            "optical microscopy frames and thickness masks (`1L`–`4L`), **not** cleanroom "
            "exfoliation recipe logs. The default dataset shown here consists of "
            f"**{surrogate.n_samples} simulated cleanroom chips** (`is_simulated=True`) "
            "grounded in mechanical exfoliation physics (Huang et al., *ACS Nano* 2015) "
            "and calibrated against empirical Zenodo 1L monolayer distributions. Upload a "
            "real cleanroom CSV above to run the exact same surrogate, SHAP, and Optuna "
            "pipeline on experimental lab logs."
        )
    elif using_uploaded:
        st.success(
            f"Loaded validated user cleanroom dataset (**{surrogate.n_samples} chips**, "
            f"sources: `{', '.join(surrogate.data_sources)}`)."
        )

    # Surrogate KPI strip
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Chips Logged", f"{surrogate.n_samples}")
    m2.metric(f"{surrogate.config.cv_folds}-Fold CV R²", f"{surrogate.cv_r2:.3f}")
    m3.metric(f"{surrogate.config.cv_folds}-Fold CV MAE", f"{surrogate.cv_mae:.3f}")
    m4.metric("Observed Mean Yield", f"{surrogate.baseline_mean_yield:.3f}")
    m5.metric("Best Observed Yield", f"{surrogate.baseline_best_yield:.3f}")

    st.divider()

    # Interactive 7-Parameter "What-If" Recipe Simulator
    st.markdown("### Interactive 7-Parameter \"What-If\" Cleanroom Recipe Simulator")
    c_left, c_right = st.columns([1.25, 1.0], gap="large")

    with c_left:
        r1a, r1b = st.columns(2)
        with r1a:
            tape_spec = EXFOLIATION_PARAM_SCHEMA["tape_type"]
            tape_type = st.selectbox(
                tape_spec["label"],
                options=list(tape_spec["choices"]),
                index=list(tape_spec["choices"]).index(tape_spec["default"]),
                key="tab2_tape_type",
                help=tape_spec["description"],
            )
        with r1b:
            clean_spec = EXFOLIATION_PARAM_SCHEMA["substrate_cleaning"]
            substrate_cleaning = st.selectbox(
                clean_spec["label"],
                options=list(clean_spec["choices"]),
                index=list(clean_spec["choices"]).index(clean_spec["default"]),
                key="tab2_substrate_cleaning",
                help=clean_spec["description"],
            )

        r2a, r2b = st.columns(2)
        with r2a:
            t_spec = EXFOLIATION_PARAM_SCHEMA["bake_temp_c"]
            bake_temp_c = st.slider(
                f"{t_spec['label']} ({t_spec['unit']})",
                min_value=float(t_spec["low"]),
                max_value=float(t_spec["high"]),
                value=float(t_spec["default"]),
                step=1.0,
                key="tab2_bake_temp",
            )
        with r2b:
            tm_spec = EXFOLIATION_PARAM_SCHEMA["bake_time_min"]
            bake_time_min = st.slider(
                f"{tm_spec['label']} ({tm_spec['unit']})",
                min_value=float(tm_spec["low"]),
                max_value=float(tm_spec["high"]),
                value=float(tm_spec["default"]),
                step=0.5,
                key="tab2_bake_time",
            )

        r3a, r3b, r3c = st.columns(3)
        with r3a:
            p_spec = EXFOLIATION_PARAM_SCHEMA["peel_speed_mm_s"]
            peel_speed_mm_s = st.slider(
                f"{p_spec['label']} ({p_spec['unit']})",
                min_value=float(p_spec["low"]),
                max_value=float(p_spec["high"]),
                value=float(p_spec["default"]),
                step=0.5,
                key="tab2_peel_speed",
            )
        with r3b:
            pr_spec = EXFOLIATION_PARAM_SCHEMA["contact_pressure_n"]
            contact_pressure_n = st.slider(
                f"{pr_spec['label']} ({pr_spec['unit']})",
                min_value=float(pr_spec["low"]),
                max_value=float(pr_spec["high"]),
                value=float(pr_spec["default"]),
                step=0.5,
                key="tab2_pressure",
            )
        with r3c:
            h_spec = EXFOLIATION_PARAM_SCHEMA["humidity_pct"]
            humidity_pct = st.slider(
                f"{h_spec['label']} ({h_spec['unit']})",
                min_value=float(h_spec["low"]),
                max_value=float(h_spec["high"]),
                value=float(h_spec["default"]),
                step=1.0,
                key="tab2_humidity",
            )

    whatif_params = {
        "tape_type": tape_type,
        "substrate_cleaning": substrate_cleaning,
        "bake_temp_c": float(bake_temp_c),
        "bake_time_min": float(bake_time_min),
        "peel_speed_mm_s": float(peel_speed_mm_s),
        "contact_pressure_n": float(contact_pressure_n),
        "humidity_pct": float(humidity_pct),
    }
    pred_mean, pred_std = predict_recipe_yield(surrogate, whatif_params)
    delta_mean = pred_mean - surrogate.baseline_mean_yield
    delta_mean_pct = (
        100.0 * delta_mean / surrogate.baseline_mean_yield
        if surrogate.baseline_mean_yield > 1e-12
        else 0.0
    )
    delta_best = pred_mean - surrogate.baseline_best_yield

    with c_right:
        w1, w2 = st.columns(2)
        w1.metric(
            "Predicted Yield (mean ± std)",
            f"{pred_mean:.3f} ± {pred_std:.3f}",
            delta=f"{delta_mean:+.3f} ({delta_mean_pct:+.1f}%) vs mean",
        )
        w2.metric(
            "Gap vs. Best Observed",
            f"{delta_best:+.3f}",
            help="Positive means the surrogate expects this recipe to outperform the best chip logged.",
        )
        fig_whatif = render_whatif_comparison_figure(
            pred_mean=pred_mean,
            pred_std=pred_std,
            baseline_mean=surrogate.baseline_mean_yield,
            baseline_best=surrogate.baseline_best_yield,
        )
        try:
            st.pyplot(fig_whatif, **_stretch_kwargs(st.pyplot))
        finally:
            plt.close(fig_whatif)

    st.divider()

    # Grouped SHAP Importance + On-Demand Optuna TPE Optimizer
    shap_col, opt_col = st.columns([1.0, 1.15], gap="large")

    with shap_col:
        st.markdown("### Grouped SHAP Parameter Attribution")
        fig_shap = render_shap_importance_figure(shap_summary)
        try:
            st.pyplot(fig_shap, **_stretch_kwargs(st.pyplot))
        finally:
            plt.close(fig_shap)
        top3 = ", ".join(
            EXFOLIATION_PARAM_SCHEMA[name]["label"]
            for name in shap_summary.ranked_features[:3]
        )
        st.caption(
            f"Top 3 yield drivers: **{top3}**. "
            f"Grouped TreeExplainer additivity error: `{shap_summary.max_additivity_error:.2e}`."
        )

    with opt_col:
        st.markdown("### Optuna TPE Bayesian Recipe Optimizer")
        oc1, oc2 = st.columns(2)
        with oc1:
            n_trials = st.slider(
                "Optuna Trial Budget",
                min_value=20,
                max_value=100,
                value=40,
                step=10,
                key="tab2_optuna_trials",
            )
        with oc2:
            exploration_beta = st.slider(
                "Exploration Weight (UCB β)",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
                key="tab2_optuna_beta",
                help="0.0 maximizes expected yield; >0 favors uncertain high-upside recipes.",
            )

        run_opt = st.button(
            "Run Optuna Bayesian Optimizer",
            type="primary",
            key="tab2_run_optuna",
            **_stretch_kwargs(st.button),
        )
        state_key = "tab2_optuna_result_bundle"
        if run_opt:
            opt_cfg = OptimizationConfig(
                **{
                    **surrogate.config.to_dict(),
                    "n_trials": int(n_trials),
                    "exploration_beta": float(exploration_beta),
                    "top_n_recipes": 5,
                }
            )
            with st.spinner(f"Running {n_trials} Optuna TPE trials..."):
                opt_res = run_bayesian_recipe_optimization(
                    surrogate, active_df, config=opt_cfg
                )
            st.session_state[state_key] = {"csv_sha": csv_sha, "result": opt_res}

        cached_opt = st.session_state.get(state_key)
        if cached_opt is not None and cached_opt.get("csv_sha") == csv_sha:
            opt_res: OptimizationResult = cached_opt["result"]
            o1, o2, o3 = st.columns(3)
            o1.metric(
                "Optuna Best Yield",
                f"{opt_res.best_predicted_yield:.3f} ± {opt_res.best_predicted_std:.3f}",
            )
            o2.metric(
                "Lift vs. Mean",
                f"{opt_res.lift_vs_baseline_mean:+.3f}",
                delta=f"{opt_res.lift_vs_baseline_mean_pct:+.1f}%",
            )
            o3.metric(
                "Lift vs. Best Observed",
                f"{opt_res.lift_vs_baseline_best:+.3f}",
                delta=f"{opt_res.lift_vs_baseline_best_pct:+.1f}%",
            )
            fig_opt = render_optuna_history_figure(opt_res)
            try:
                st.pyplot(fig_opt, **_stretch_kwargs(st.pyplot))
            finally:
                plt.close(fig_opt)
        else:
            st.info(
                "Click **Run Optuna Bayesian Optimizer** to search the 7D cleanroom "
                "parameter space for diverse high-yield exfoliation recipes."
            )

    # Diverse Top-5 Optuna Recommendations Table (full width when available)
    cached_opt = st.session_state.get("tab2_optuna_result_bundle")
    if cached_opt is not None and cached_opt.get("csv_sha") == csv_sha:
        opt_res = cached_opt["result"]
        st.markdown("#### Diverse Top-5 Recommended Cleanroom Recipes")
        top_df = pd.DataFrame(opt_res.top_recipes)
        st.dataframe(top_df, hide_index=True, **_stretch_kwargs(st.dataframe))
        top_json = json.dumps(
            {
                "is_simulated": bool(surrogate.is_simulated_data),
                "n_trials": int(opt_res.n_trials),
                "top_recipes": opt_res.top_recipes,
            },
            indent=2,
            allow_nan=False,
        )
        st.download_button(
            label="Download Top-5 Suggested Recipes (JSON)",
            data=top_json.encode("utf-8"),
            file_name="optuna_top5_cleanroom_recipes.json",
            mime="application/json",
            key="tab2_dl_recipes",
        )


def _render_tab3_benchmark(st: Any) -> None:
    """Render Tab 3: Held-Out Benchmark & Pipeline Overview."""
    st.subheader("Official 1,362-Frame Held-Out Test Benchmark & Pipeline Overview")
    st.markdown(
        """
        All segmentation models are evaluated on the **zero-leakage official Zenodo 2DMatGMM
        test split (`1,362` full `1920 × 1200` optical microscopy frames)** after training on
        `340` frames and validating/tuning on `85` frames. Both models operate on
        substrate-normalized relative RGB optical contrast
        $C_c = (I_{\\mathrm{bg},c} - I_c) / I_{\\mathrm{bg},c}$ to handle bimodal
        **Blue-Teal** vs. **Violet-Purple** $\\text{SiO}_2/\\text{Si}$ wafer batches.
        """
    )

    gmm_metrics = load_json_if_exists(DEFAULT_METADATA_DIR / "baseline_gmm_metrics.json")
    unet_metrics = load_json_if_exists(DEFAULT_METADATA_DIR / "unet_metrics.json")
    yield_report = load_json_if_exists(DEFAULT_METADATA_DIR / "yield_optimization_report.json")

    comp_df = build_benchmark_comparison_df(gmm_metrics, unet_metrics)
    if not comp_df.empty:
        st.markdown("#### Overall Held-Out Test Comparison")
        st.dataframe(comp_df, hide_index=True, **_stretch_kwargs(st.dataframe))
    else:
        st.warning(
            "Benchmark JSON files (`data/metadata/baseline_gmm_metrics.json` and "
            "`data/metadata/unet_metrics.json`) were not found."
        )

    layer_df = build_per_layer_benchmark_df(gmm_metrics, unet_metrics)
    if not layer_df.empty:
        st.markdown("#### Per-Layer Flake Detection Breakdown (`IoU >= 0.50`, `area >= 200 px`)")
        st.dataframe(layer_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    if yield_report is not None:
        st.divider()
        st.markdown("#### Step 5 Yield Optimization Report Summary")
        prov = yield_report.get("provenance", {})
        surr = yield_report.get("surrogate_metrics") or yield_report.get("surrogate") or {}
        opt_rep = yield_report.get("optimization", {})
        y1, y2, y3, y4 = st.columns(4)
        y1.metric(
            "Dataset Provenance",
            "Simulated (Calibrated)" if prov.get("is_simulated", True) else "Experimental",
        )
        y2.metric("Surrogate 5-Fold CV R²", f"{float(surr.get('cv_r2', 0.0)):.3f}")
        y3.metric(
            "Optuna Best Predicted Yield",
            f"{float(opt_rep.get('best_predicted_yield', 0.0)):.3f}",
        )
        y4.metric(
            "Yield Lift vs. Mean",
            f"{float(opt_rep.get('lift_vs_baseline_mean_pct', 0.0)):+.1f}%",
        )

    st.divider()
    st.markdown("#### Key Pipeline Figures")
    figure_specs = [
        (
            "02_rgb_optical_contrast_clusters.png",
            "Figure 02 — RGB Optical Contrast Clusters Across Bimodal SiO2/Si Substrates",
        ),
        (
            "06_baseline_vs_unet_comparison.png",
            "Figure 06 — Contrast-GMM vs. PyTorch U-Net (1,362 Held-Out Test Frames)",
        ),
        (
            "08_top_k_raman_candidates.png",
            "Figure 08 — Top-K Raman/AFM Verification Contact Sheet & Quality Landscape",
        ),
        (
            "09_yield_feature_importance_shap.png",
            "Figure 09 — Grouped SHAP Feature Attribution for Cleanroom Yield",
        ),
        (
            "10_bayesian_recipe_optimization.png",
            "Figure 10 — Optuna TPE Bayesian Recipe Optimization & Response Surface",
        ),
    ]
    existing_figs = [
        (DEFAULT_FIGURES_DIR / fname, caption)
        for fname, caption in figure_specs
        if (DEFAULT_FIGURES_DIR / fname).is_file()
    ]
    if not existing_figs:
        st.caption("No generated figures found in `outputs/figures/`.")
    else:
        for idx in range(0, len(existing_figs), 2):
            row_figs = existing_figs[idx : idx + 2]
            cols = st.columns(len(row_figs))
            for col, (fig_path, caption) in zip(cols, row_figs):
                with col:
                    fig_rgb = load_rgb_image(fig_path)
                    st.image(fig_rgb, caption=caption, **_stretch_kwargs(st.image))


def main() -> None:
    """Launch the Streamlit Graphene Flake Pipeline interactive dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="Graphene Flake Inspector & Yield Optimizer",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css(st)
    _render_hero_banner(st)

    cfg = load_app_config()
    cfg_json = json.dumps(cfg, sort_keys=True)
    analysis_cfg = AnalysisConfig.from_dict(cfg) if cfg else AnalysisConfig()
    loaders = _build_cached_loaders(st)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 Live Flake Inspector & Gallery",
            "⚗️ Exfoliation Yield & Recipe Optimizer",
            "📊 Held-Out Benchmark & Pipeline Overview",
        ]
    )

    with tab1:
        _render_tab1_inspector(
            st,
            cfg=cfg,
            cfg_json=cfg_json,
            analysis_cfg=analysis_cfg,
            loaders=loaders,
        )
    with tab2:
        _render_tab2_optimizer(
            st,
            cfg=cfg,
            cfg_json=cfg_json,
            loaders=loaders,
        )
    with tab3:
        _render_tab3_benchmark(st)


if __name__ == "__main__":
    main()
