# Graphene Flake Detection & Yield Analytics Pipeline

[![Kaggle GPU Notebook](https://img.shields.io/badge/Kaggle-GPU%20Training%20%26%20Eval-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline)
[![Dataset DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.8042835-blue)](https://doi.org/10.5281/zenodo.8042835)

Computer vision and deep learning pipeline for detecting, segmenting, and characterizing mechanically exfoliated graphene flakes (`1L`–`4L`) from optical microscopy images, paired with a data-driven exfoliation yield analysis module.

## Reproducible Cloud Training

Full 40-epoch PyTorch U-Net training (`--amp --cache-ram` on a Kaggle Tesla T4 GPU) and held-out test evaluation on all `1,362` official microscopy frames are publicly reproducible on Kaggle:

- **Public Kaggle Notebook:** [kaggle.com/code/sushmoynandi/graphene-flake-pipeline](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline)
- **Executed Notebook in Repo:** [notebooks/02_baseline_vs_dl_eval.ipynb](notebooks/02_baseline_vs_dl_eval.ipynb)

## Pipeline Overview

1. **Preprocess (`preprocessing.py`)**: Substrate-median relative RGB optical contrast $C_c = (I_{\text{bg}, c} - I_{\text{flake}, c}) / I_{\text{bg}, c}$ plus optional Gaussian flat-field correction. Empirical EDA ([01_eda_optical_contrast.ipynb](notebooks/01_eda_optical_contrast.ipynb)) showed the Zenodo frames are already illumination-calibrated (`< 0.01` quadrant spread) and span two $\text{SiO}_2$ substrate batches (Blue-Teal and Violet-Purple); relative contrast separates `1L`–`4L` cleanly (`~+0.10/layer` in $C_R, C_G$).
2. **Detect & Segment (`models/`)**:
   - **Physics Baseline (`contrast_gmm.py`)**: Two-component-per-layer 3D RGB optical-contrast GMM (Stage A) with exact Cauchy-Schwarz bounding-box pre-filtering + flake-level Logistic Regression false-positive filter (Stage B).
   - **Deep Learning (`unet.py`)**: 4-level PyTorch `GrapheneUNet` (`2.77M` params) trained with foreground-aware patch sampling (`75%` flake-centered), D4 dihedral symmetries, and Focal ($\gamma = 2.0$) + Foreground Soft Dice loss, evaluated via Hann-blended overlapping sliding windows (`60` tiles per `1920x1200` chip).
3. **Analyze (`analyze.py`)**: Per-flake layer class (`1L`–`4L`), physical area ($\mu\text{m}^2$), shape descriptors (aspect ratio, solidity), surface cleanliness score, and Top-K Raman/AFM verification candidates.
4. **Optimize (`optimize.py`)**: Chip-level exfoliation log schema linking process parameters to usable monolayer yield (SHAP feature importance + Optuna Bayesian optimization prototype).

## Held-Out Test Benchmark (`1,362` Official `1920x1200` Frames)

Both models were trained and validated on the identical zero-leakage split ([data/metadata/splits.json](data/metadata/splits.json): `340` train-fit / `85` validation) and evaluated once on all `1,362` official test frames (`3,245` ground-truth flakes, `IoU >= 0.50`, `area >= 200 px`). Full JSON logs live in [baseline_gmm_metrics.json](data/metadata/baseline_gmm_metrics.json) and [unet_metrics.json](data/metadata/unet_metrics.json).

| Class | Px IoU (GMM / U-Net) | Px Dice (GMM / U-Net) | Flake Rec (GMM / U-Net) | Flake F1 (GMM / U-Net) | Flake PR-AUC (GMM / U-Net) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1L (Monolayer)** | `0.719` / **`0.726`** | `0.836` / **`0.841`** | `0.685` / **`0.801`** | `0.749` / **`0.754`** | `0.646` / **`0.753`** (`+0.107`) |
| **2L (Bilayer)** | **`0.695`** / `0.529` | **`0.820`** / `0.692` | `0.671` / **`0.753`** | `0.704` / **`0.707`** | `0.602` / **`0.693`** (`+0.091`) |
| **3L (Trilayer)** | **`0.718`** / `0.643` | **`0.836`** / `0.783` | `0.772` / **`0.816`** | **`0.740`** / `0.677` | `0.704` / **`0.748`** (`+0.044`) |
| **4L (Quadlayer)** | `0.549` / **`0.653`** | `0.709` / **`0.790`** | `0.525` / **`0.695`** | `0.581` / **`0.635`** | `0.456` / **`0.599`** (`+0.143`) |
| **FG Macro (`1L`–`4L`)** | **`0.670`** / `0.638` | **`0.800`** / `0.776` | `0.663` / **`0.766`** | `0.693` / `0.693` | `0.602` / **`0.698`** (`+0.096`) |

- **Inference speed:** Contrast-GMM runs at `169.8 ms/img` (`5.89 FPS`) on CPU; 60-tile PyTorch U-Net runs at `313.4 ms/img` (`3.19 FPS`) on a Tesla T4 GPU.
- **Practical takeaway:** PyTorch U-Net improves **Flake PR-AUC across every layer (`+9.6 pp` macro; `+10.7 pp` on 1L monolayers, `+14.3 pp` on 4L)**, lifts monolayer recall from `68.5%` to `80.1%`, and eliminates pixel-level salt-and-pepper holes inside flake masks. Contrast-GMM remains faster on CPU and higher-precision at default thresholds (`0.881` vs `0.732` pixel precision) due to Stage B FP gating.

![RGB Optical Contrast Clusters](outputs/figures/02_rgb_optical_contrast_clusters.png)
![Baseline vs U-Net Comparison](outputs/figures/06_baseline_vs_unet_comparison.png)
![Qualitative Overlays](outputs/figures/07_qualitative_gmm_vs_unet_overlays.png)

## Project Structure

```text
graphene-flake-pipeline/
├── configs/                  # YAML experiment & model configs
├── data/
│   ├── raw/                  # Original optical microscopy images & masks (gitignored)
│   ├── processed/            # Normalized images, tiled patches & splits (gitignored)
│   └── metadata/             # Splits, flake stats, GMM & U-Net metrics JSONs
├── notebooks/                # EDA, GMM vs U-Net (Kaggle GPU), yield analysis
├── src/graphene_pipeline/    # Reusable Python ML/CV package
│   ├── models/               # Contrast-GMM baseline & PyTorch GrapheneUNet
│   ├── preprocessing.py      # Flat-field correction & relative optical contrast
│   ├── dataset.py            # Foreground-aware patch sampling & D4 augmentations
│   ├── losses.py             # AMP-safe Multi-Class Focal + Soft Dice loss
│   ├── metrics.py            # Streaming pixel confusion matrix & flake PR-AUC
│   ├── analyze.py            # Flake geometry, cleanliness & Raman/AFM ranker
│   └── optimize.py           # Process-parameter to yield optimization
├── scripts/                  # CLI scripts (download_data, train, evaluate, infer)
├── outputs/                  # Checkpoints (gitignored), figures & flake catalogs
├── app/                      # Lightweight Streamlit inspection demo
└── tests/                    # Unit tests (76 passing)
```

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

# 1. Download Zenodo 2DMatGMM graphene dataset (~539 MB)
python scripts/download_data.py

# 2. Fit, tune, and evaluate the CPU Contrast-GMM baseline
python scripts/evaluate.py --config configs/default.yaml --model contrast_gmm --split test

# 3. Train and evaluate PyTorch U-Net (recommended on GPU)
python scripts/train.py --config configs/default.yaml --amp --cache-ram
python scripts/evaluate.py --config configs/default.yaml --model unet --split test

# 4. Run unit test suite
pytest tests -v
```

## Open Dataset Reference

- **2DMatGMM Graphene Microscopy Dataset (MIT License):** [Zenodo DOI 10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835)
