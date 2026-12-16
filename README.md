# Graphene Flake Detection & Yield Analytics Pipeline

Automated computer vision and deep learning pipeline for detecting, segmenting, and characterizing mechanically exfoliated graphene flakes from optical microscopy images, coupled with a data-driven exfoliation yield analysis module.

## Pipeline Overview

1. **Preprocess (`preprocessing.py`)**: Flat-field illumination correction and relative RGB optical contrast normalization.
2. **Detect & Segment (`models/`)**: Physics-informed RGB optical contrast + GMM baseline benchmarked against a lightweight PyTorch U-Net (with Dice + Focal loss for monolayer class imbalance).
3. **Analyze (`analyze.py`)**: Extract per-flake layer class (1L / 2L / few-layer / bulk), area, shape descriptors (aspect ratio, solidity), surface cleanliness score, and Top-K Raman/AFM verification candidates.
4. **Optimize (`optimize.py`)**: Structured chip-level exfoliation log schema linking process parameters to flake yield statistics (feature importance + Bayesian optimization prototype).

## Project Structure

```text
graphene-flake-pipeline/
├── configs/                  # YAML experiment & model configs
├── data/
│   ├── raw/                  # Original optical microscopy images & masks (gitignored)
│   ├── processed/            # Normalized images, tiled patches & splits (gitignored)
│   └── metadata/             # Chip exfoliation logs & flake tables
├── notebooks/                # EDA, model comparison & yield analysis notebooks
├── src/graphene_pipeline/    # Reusable Python ML/CV package
│   ├── models/               # Classical GMM baseline & PyTorch U-Net
│   ├── preprocessing.py      # Flat-field correction & relative optical contrast
│   ├── dataset.py            # PyTorch Dataset & microscopy augmentations
│   ├── losses.py             # Dice + Focal loss for rare monolayer classes
│   ├── metrics.py            # Per-class IoU, Dice, Precision/Recall, PR-AUC
│   ├── analyze.py            # Flake geometry, cleanliness & Raman/AFM ranker
│   └── optimize.py           # Process-parameter to yield optimization
├── scripts/                  # CLI scripts (download, train, evaluate, infer)
├── outputs/                  # Model checkpoints, plots & exported flake catalogs
├── app/                      # Lightweight Streamlit inspection demo
└── tests/                    # Unit tests
```

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Open Dataset Reference

- **2DMatGMM Graphene Microscopy Dataset (MIT License):** [Zenodo DOI 10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835)
