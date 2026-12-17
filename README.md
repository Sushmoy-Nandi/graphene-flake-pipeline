# Graphene flake detection and yield analysis

[![Live Demo](https://img.shields.io/badge/demo-streamlit-5ea8d8)](https://graphene-flake-pipeline.streamlit.app/)
[![Kaggle Notebook](https://img.shields.io/badge/training-kaggle_T4_GPU-5ea8d8)](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline)
[![Zenodo Dataset](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.8042835-5ea8d8)](https://doi.org/10.5281/zenodo.8042835)

This project finds and classifies mechanically exfoliated graphene flakes (1L to 4L) in optical microscope images on SiO2/Si wafers, ranks the best candidates for Raman or AFM checks, and tests Bayesian optimization for cleanroom exfoliation recipes.

You can try the trained models in the [live Streamlit app](https://graphene-flake-pipeline.streamlit.app/) or reproduce the full 40-epoch PyTorch U-Net training and 1,362-image evaluation in the [public Kaggle notebook](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline). All three executed notebooks are also saved in the repo: [01_eda_optical_contrast.ipynb](notebooks/01_eda_optical_contrast.ipynb), [02_baseline_vs_dl_eval.ipynb](notebooks/02_baseline_vs_dl_eval.ipynb), and [03_yield_optimization_demo.ipynb](notebooks/03_yield_optimization_demo.ipynb).

## How the pipeline works

1. Preprocessing ([preprocessing.py](src/graphene_pipeline/preprocessing.py)) converts each image to relative RGB optical contrast against the bare substrate median: $C_c = (I_{\text{bg}, c} - I_{\text{flake}, c}) / I_{\text{bg}, c}$. Checking the Zenodo dataset first ([01_eda_optical_contrast.ipynb](notebooks/01_eda_optical_contrast.ipynb)) showed that the images are already flat-field calibrated (under 0.01 brightness spread across quadrants) and come from two SiO2 wafer batches, `blue_teal` and `violet_purple`. Relative contrast separates 1L to 4L cleanly, stepping by roughly +0.10 per layer in $C_R$ and $C_G$. Gaussian flat-field correction is also implemented and can be turned on in the config if a microscope has uneven lighting.

2. Segmentation ([models/](src/graphene_pipeline/models/)) compares two approaches on the same split. The baseline ([contrast_gmm.py](src/graphene_pipeline/models/contrast_gmm.py)) fits a two-component 3D optical-contrast GMM per layer (Stage A, sped up with an exact Cauchy-Schwarz bounding-box check) and filters out dust or tape false positives with a Logistic Regression classifier on flake features (Stage B). The deep learning model ([unet.py](src/graphene_pipeline/models/unet.py)) is a 4-level PyTorch `GrapheneUNet` (2.77M parameters) trained with 75% flake-centered patches, D4 flips and rotations, and Focal ($\gamma = 2.0$) plus Foreground Soft Dice loss. At test time it runs over 60 overlapping Hann-blended tiles per 1920x1200 frame.

3. Flake analysis ([analyze.py](src/graphene_pipeline/analyze.py), [scripts/infer.py](scripts/infer.py)) measures each detected flake's layer class, area in $\mu\text{m}^2$ (at 0.387 µm/px), aspect ratio, solidity, circularity, interior cleanliness score, and Top-K Raman/AFM priority.

4. Yield optimization ([optimize.py](src/graphene_pipeline/optimize.py), [03_yield_optimization_demo.ipynb](notebooks/03_yield_optimization_demo.ipynb)) links seven cleanroom exfoliation parameters to usable monolayer yield per chip using 5-fold cross-validated tree models, grouped SHAP scores, and Optuna TPE search.

5. Inspection app ([app/demo.py](app/demo.py)) wraps the whole workflow into a three-tab Streamlit interface with four bundled held-out test chips, custom image upload, model switching, a filterable flake gallery, Raman crosshairs, and a recipe simulator.

## Test results (1,362 held-out images)

Both models were trained on the same split ([data/metadata/splits.json](data/metadata/splits.json): 340 train, 85 validation) and tested once on all 1,362 official Zenodo test images (3,245 ground-truth flakes, `IoU >= 0.50`, `area >= 200 px`). Raw evaluation logs are in [baseline_gmm_metrics.json](data/metadata/baseline_gmm_metrics.json) and [unet_metrics.json](data/metadata/unet_metrics.json).

| Class | Px IoU (GMM / U-Net) | Px Dice (GMM / U-Net) | Flake Rec (GMM / U-Net) | Flake F1 (GMM / U-Net) | Flake PR-AUC (GMM / U-Net) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1L (Monolayer) | 0.719 / **0.726** | 0.836 / **0.841** | 0.685 / **0.801** | 0.749 / **0.754** | 0.646 / **0.753** (+0.107) |
| 2L (Bilayer) | **0.695** / 0.529 | **0.820** / 0.692 | 0.671 / **0.753** | 0.704 / **0.707** | 0.602 / **0.693** (+0.091) |
| 3L (Trilayer) | **0.718** / 0.643 | **0.836** / 0.783 | 0.772 / **0.816** | **0.740** / 0.677 | 0.704 / **0.748** (+0.044) |
| 4L (Quadlayer) | 0.549 / **0.653** | 0.709 / **0.790** | 0.525 / **0.695** | 0.581 / **0.634** | 0.456 / **0.599** (+0.143) |
| FG macro (1L to 4L) | **0.670** / 0.638 | **0.800** / 0.776 | 0.663 / **0.766** | 0.693 / 0.693 | 0.602 / **0.698** (+0.096) |

Contrast-GMM runs at 169.8 ms per image (5.89 FPS) on CPU, while the 60-tile PyTorch U-Net runs at 313.4 ms per image (3.19 FPS) on a Tesla T4 GPU.

PyTorch U-Net improves Flake PR-AUC on every layer (+9.6 percentage points macro, +10.7 on 1L monolayers, and +14.3 on 4L). It also lifts monolayer recall from 68.5% to 80.1% and produces cleaner masks without salt-and-pepper holes. Contrast-GMM is much faster on CPU and keeps higher pixel precision at default thresholds (0.881 vs 0.732) because of its Stage B classifier.

![RGB optical contrast clusters](outputs/figures/02_rgb_optical_contrast_clusters.png)
![Contrast-GMM vs PyTorch U-Net comparison](outputs/figures/06_baseline_vs_unet_comparison.png)
![Qualitative segmentation overlays](outputs/figures/07_qualitative_gmm_vs_unet_overlays.png)

## Flake analysis and Raman candidate ranking

[analyze.py](src/graphene_pipeline/analyze.py) and [scripts/infer.py](scripts/infer.py) turn either model's predictions into a CSV flake catalog and a ranked shortlist for Raman spectroscopy (2D/G ratio) or AFM checks.

To score surface cleanliness without picking up diffraction fringes at flake edges, each mask is eroded by 2 pixels before measuring interior contrast spread (`interior_contrast_std`) and outlier pixel fraction (`residue_pixel_frac`). Dirty areas like tape glue, wrinkles, or bubbles lower the score automatically.

Checked against ground truth on held-out test images (`IoU >= 0.50`, exact 1L match):

- Contrast-GMM (150 test frames, 298 flakes) hit 10/10 (100%) Precision@10 with IoU between 0.64 and 0.94 at 179.2 ms per image on CPU ([top_k_raman_candidates_contrast_gmm.json](outputs/catalogs/top_k_raman_candidates_contrast_gmm.json)).
- PyTorch U-Net (35 test frames, 164 flakes) hit 4/4 (100%) Precision@4 and 7/10 (70%) Precision@10, and the cleanliness check flagged its glare and residue false positives as `"Raman + AFM"` before measurement ([top_k_raman_candidates_unet.json](outputs/catalogs/top_k_raman_candidates_unet.json)).

![Top-K Raman and AFM candidates](outputs/figures/08_top_k_raman_candidates.png)

## Exfoliation yield optimization

> Note on data source: The Zenodo 2DMatGMM dataset only contains microscope images and layer masks. It does not include cleanroom exfoliation logs. Because of that, [simulated_exfoliation_logs.csv](data/metadata/simulated_exfoliation_logs.csv) (120 chips, marked `is_simulated=True` and `data_source="simulated_calibrated"`) is a synthetic dataset matched to real Zenodo monolayer distributions. The aggregation helper (`aggregate_chip_yield()`) and CSV validator (`validate_exfoliation_log_df()`) accept real cleanroom logs in the same schema without changing any code.

Full details are in [03_yield_optimization_demo.ipynb](notebooks/03_yield_optimization_demo.ipynb) and [yield_optimization_report.json](data/metadata/yield_optimization_report.json).

Using 5-fold cross-validation across the 120 chips, `GradientBoostingRegressor` gets CV $R^2 = 0.830$ (MAE 0.070, RMSE 0.100), ahead of a `RandomForestRegressor` baseline (CV $R^2 = 0.769$, MAE 0.086). Grouped SHAP values from `TreeExplainer` (max additivity error 1.36e-15) rank post-contact bake temperature (0.1051, 32.5%) and substrate cleaning (0.0965, 29.8%, with `o2_plasma` at +0.125 vs `solvent_only` at -0.145) as the main drivers, followed by peel speed (0.0391, 12.1%) and relative humidity (0.0334, 10.3%).

Running 80 Optuna TPE trials (`seed=42`) lifts predicted yield from the observed mean of 0.566 (SD 0.243) to 0.936 ± 0.017 (+65.3%). All five top recipes suggested by Optuna use `o2_plasma` cleaning, a 100 to 124 °C bake, and slow peeling (0.7 to 3.9 mm/s).

![Grouped SHAP feature importance](outputs/figures/09_yield_feature_importance_shap.png)
![Optuna Bayesian recipe optimization](outputs/figures/10_bayesian_recipe_optimization.png)

## Web app

The live app is hosted at [graphene-flake-pipeline.streamlit.app](https://graphene-flake-pipeline.streamlit.app/) and built in [app/demo.py](app/demo.py), loosely inspired by `flakedemo.uslu.tech`. It has three tabs:

1. Flake inspector: inspect four bundled MIT-licensed Zenodo test chips ([app/sample_chips/](app/sample_chips/README.md)) covering both `blue_teal` and `violet_purple` wafers, or upload your own microscope image. You can switch between Contrast-GMM and PyTorch U-Net, view optical contrast maps and Top-K Raman crosshairs, sort cropped flake cards, and export CSV or JSON catalogs.
2. Yield optimizer: upload a real cleanroom CSV (or test the default simulated log), change the seven exfoliation parameters to see live predicted yield (mean ± std), inspect SHAP importance, and run Optuna search on demand.
3. Held-out benchmark: view the 1,362-image model metrics and saved pipeline figures.

### Setup and commands or with Docker

```bash
# Run locally with Streamlit
streamlit run app/demo.py

# Or build and run in Docker (port 7860)
docker build -t graphene-flake-demo .
docker run -p 7860:7860 \
  -e GRAPHENE_GMM_URL="https://<release-url>/contrast_gmm.joblib" \
  -e GRAPHENE_UNET_URL="https://<release-url>/unet_best.pt" \
  graphene-flake-demo
```

For cloud deployments (such as Streamlit Community Cloud or Docker containers), either place `contrast_gmm.joblib` and `unet_best.pt` under `outputs/checkpoints/` or set `GRAPHENE_GMM_URL` and `GRAPHENE_UNET_URL` (HTTPS only) to download them from a GitHub Release on startup.

## Project layout

```text
graphene-flake-pipeline/
├── .streamlit/               # Dark graphite Streamlit theme config
├── app/
│   ├── demo.py               # 3-tab Streamlit inspection and recipe app
│   └── sample_chips/         # 4 MIT-licensed held-out Zenodo test chips (1.17 MB)
├── configs/                  # YAML experiment, analysis, and optimization settings
├── data/
│   ├── raw/                  # Raw optical microscopy images and masks (gitignored)
│   ├── processed/            # Processed patches and caches (gitignored)
│   └── metadata/             # Splits, flake stats, benchmark JSONs, simulated logs, yield report
├── notebooks/                # 01 EDA, 02 GMM vs U-Net (Kaggle GPU), 03 yield optimization
├── src/graphene_pipeline/    # Python package (no OpenCV dependency)
│   ├── models/               # Contrast-GMM baseline and PyTorch GrapheneUNet
│   ├── preprocessing.py      # Flat-field correction and relative optical contrast
│   ├── dataset.py            # Flake-centered patch sampler and D4 augmentations
│   ├── losses.py             # AMP-safe Multi-Class Focal and Soft Dice loss
│   ├── metrics.py            # Streaming pixel confusion matrix and flake PR-AUC
│   ├── analyze.py            # Flake geometry, cleanliness scoring, and Raman ranker
│   └── optimize.py           # Chip yield aggregation, CV surrogate, SHAP, and Optuna TPE
├── scripts/                  # CLI entry points (download_data, train, evaluate, infer)
├── outputs/                  # Model checkpoints (gitignored), figures (01-10), flake catalogs
├── tests/                    # Unit and Streamlit AppTest suite (160 tests)
├── Dockerfile                # CPU container image (port 7860)
└── .dockerignore
```

## Setup and commands

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

# 1. Download the Zenodo 2DMatGMM graphene dataset (~539 MB)
python scripts/download_data.py

# 2. Fit and evaluate the CPU Contrast-GMM baseline
python scripts/evaluate.py --config configs/default.yaml --model contrast_gmm --split test

# 3. Train and evaluate PyTorch U-Net (GPU recommended)
python scripts/train.py --config configs/default.yaml --amp --cache-ram
python scripts/evaluate.py --config configs/default.yaml --model unet --split test

# 4. Run flake characterization and Top-K Raman/AFM ranking
python scripts/infer.py --config configs/default.yaml --model contrast_gmm --split test --max-images 150 --verify-gt

# 5. Start the Streamlit web app
streamlit run app/demo.py

# 6. Run the full test suite (160 tests)
pytest tests -v
```

## Dataset

All microscopy images and layer masks come from the open-source 2DMatGMM Graphene Microscopy Dataset (MIT License): [Zenodo DOI 10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835).
