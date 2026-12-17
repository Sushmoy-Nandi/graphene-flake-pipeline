# Graphene Flake Detection & Yield Analytics Pipeline

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://graphene-flake-pipeline.streamlit.app/)
[![Kaggle GPU Notebook](https://img.shields.io/badge/Kaggle-GPU%20Training%20%26%20Eval-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline)
[![Dataset DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.8042835-blue)](https://doi.org/10.5281/zenodo.8042835)
[![Tests](https://img.shields.io/badge/pytest-160%20passing-brightgreen)](#quick-start)

End-to-end computer vision, deep learning, flake characterization, and process-optimization pipeline for mechanically exfoliated graphene (`1L`–`4L`) on $\text{SiO}_2/\text{Si}$ optical microscopy chips (`Image → Detect → Analyse → Improve`), complete with a `flakedemo`-inspired interactive Streamlit dashboard.

## Reproducible Cloud Training

Full 40-epoch PyTorch U-Net training (`--amp --cache-ram` on a Kaggle Tesla T4 GPU) and held-out test evaluation on all `1,362` official microscopy frames are publicly reproducible on Kaggle:

- **Public Kaggle Notebook:** [kaggle.com/code/sushmoynandi/graphene-flake-pipeline](https://www.kaggle.com/code/sushmoynandi/graphene-flake-pipeline)
- **Executed Notebooks in Repo:** [01_eda_optical_contrast.ipynb](notebooks/01_eda_optical_contrast.ipynb) · [02_baseline_vs_dl_eval.ipynb](notebooks/02_baseline_vs_dl_eval.ipynb) · [03_yield_optimization_demo.ipynb](notebooks/03_yield_optimization_demo.ipynb)

## Pipeline Overview

1. **Preprocess (`preprocessing.py`)**: Substrate-median relative RGB optical contrast $C_c = (I_{\text{bg}, c} - I_{\text{flake}, c}) / I_{\text{bg}, c}$ plus optional Gaussian flat-field correction. Empirical EDA ([01_eda_optical_contrast.ipynb](notebooks/01_eda_optical_contrast.ipynb)) showed the Zenodo frames are already illumination-calibrated (`< 0.01` quadrant spread) and span two $\text{SiO}_2$ substrate batches (`blue_teal` and `violet_purple`); relative contrast separates `1L`–`4L` cleanly (`~+0.10/layer` in $C_R, C_G$).
2. **Detect & Segment (`models/`)**:
   - **Physics Baseline (`contrast_gmm.py`)**: Two-component-per-layer 3D RGB optical-contrast GMM (Stage A) with exact Cauchy-Schwarz bounding-box pre-filtering + flake-level Logistic Regression false-positive filter (Stage B).
   - **Deep Learning (`unet.py`)**: 4-level PyTorch `GrapheneUNet` (`2.77M` params) trained with foreground-aware patch sampling (`75%` flake-centered), D4 dihedral symmetries, and Focal ($\gamma = 2.0$) + Foreground Soft Dice loss, evaluated via Hann-blended overlapping sliding windows (`60` tiles per `1920x1200` chip).
3. **Analyze (`analyze.py`, `scripts/infer.py`)**: Per-flake layer class (`1L`–`4L`), calibrated physical area ($\mu\text{m}^2$ at `0.387 µm/px`), morphology (aspect ratio, solidity, circularity), boundary-eroded interior optical cleanliness score, and Top-K Raman/AFM verification shortlist.
4. **Improve (`optimize.py`, `03_yield_optimization_demo.ipynb`)**: Chip-level exfoliation log schema linking 7 cleanroom process parameters to usable monolayer yield via zero-leakage 5-fold CV tree surrogates, grouped SHAP attribution, and Optuna TPE Bayesian recipe optimization.
5. **Inspect (`app/demo.py`)**: Interactive 3-tab Streamlit web application with 4 bundled held-out Zenodo sample chips, live image upload, Contrast-GMM vs. PyTorch U-Net switching, filterable Flake Gallery, Raman/AFM targeting crosshairs, and an interactive cleanroom recipe optimizer.

## Held-Out Test Benchmark (`1,362` Official `1920x1200` Frames)

Both models were trained and validated on the identical zero-leakage split ([data/metadata/splits.json](data/metadata/splits.json): `340` train-fit / `85` validation) and evaluated once on all `1,362` official test frames (`3,245` ground-truth flakes, `IoU >= 0.50`, `area >= 200 px`). Full JSON logs live in [baseline_gmm_metrics.json](data/metadata/baseline_gmm_metrics.json) and [unet_metrics.json](data/metadata/unet_metrics.json).

| Class | Px IoU (GMM / U-Net) | Px Dice (GMM / U-Net) | Flake Rec (GMM / U-Net) | Flake F1 (GMM / U-Net) | Flake PR-AUC (GMM / U-Net) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1L (Monolayer)** | `0.719` / **`0.726`** | `0.836` / **`0.841`** | `0.685` / **`0.801`** | `0.749` / **`0.754`** | `0.646` / **`0.753`** (`+0.107`) |
| **2L (Bilayer)** | **`0.695`** / `0.529` | **`0.820`** / `0.692` | `0.671` / **`0.753`** | `0.704` / **`0.707`** | `0.602` / **`0.693`** (`+0.091`) |
| **3L (Trilayer)** | **`0.718`** / `0.643` | **`0.836`** / `0.783` | `0.772` / **`0.816`** | **`0.740`** / `0.677` | `0.704` / **`0.748`** (`+0.044`) |
| **4L (Quadlayer)** | `0.549` / **`0.653`** | `0.709` / **`0.790`** | `0.525` / **`0.695`** | `0.581` / **`0.634`** | `0.456` / **`0.599`** (`+0.143`) |
| **FG Macro (`1L`–`4L`)** | **`0.670`** / `0.638` | **`0.800`** / `0.776` | `0.663` / **`0.766`** | `0.693` / `0.693` | `0.602` / **`0.698`** (`+0.096`) |

- **Inference speed:** Contrast-GMM runs at `169.8 ms/img` (`5.89 FPS`) on CPU; 60-tile PyTorch U-Net runs at `313.4 ms/img` (`3.19 FPS`) on a Tesla T4 GPU.
- **Practical takeaway:** PyTorch U-Net improves **Flake PR-AUC across every layer (`+9.6 pp` macro; `+10.7 pp` on 1L monolayers, `+14.3 pp` on 4L)**, lifts monolayer recall from `68.5%` to `80.1%`, and eliminates pixel-level salt-and-pepper holes inside flake masks. Contrast-GMM remains faster on CPU and higher-precision at default thresholds (`0.881` vs `0.732` pixel precision) due to Stage B FP gating.

![RGB Optical Contrast Clusters](outputs/figures/02_rgb_optical_contrast_clusters.png)
![Baseline vs U-Net Comparison](outputs/figures/06_baseline_vs_unet_comparison.png)
![Qualitative Overlays](outputs/figures/07_qualitative_gmm_vs_unet_overlays.png)

## Flake Characterization & Top-K Raman/AFM Verification

[analyze.py](src/graphene_pipeline/analyze.py) and [scripts/infer.py](scripts/infer.py) convert either model's segmentation predictions into a structured per-flake CSV catalog and a prioritized Top-K shortlist for Raman spectroscopy (`2D/G` peak ratio) or AFM confirmation:

- **Physics-informed cleanliness score:** Erodes each flake mask by `2 px` to remove diffraction-edge bias, then scores interior RGB optical-contrast uniformity (`interior_contrast_std`) and outlier pixel fraction (`residue_pixel_frac`) to flag adhesive glue residue, wrinkles, or bubbles.
- **Held-out Precision@10 verification (`IoU >= 0.50`, exact `1L` class match):**
  - **Contrast-GMM (`150` test frames, `298` detected flakes):** **`10/10` (`100%`)** verified `1L` monolayers (`IoU 0.64–0.94`, `179.2 ms/img` CPU mean). See [top_k_raman_candidates_contrast_gmm.json](outputs/catalogs/top_k_raman_candidates_contrast_gmm.json).
  - **PyTorch U-Net (`35` test frames, `164` detected flakes):** **`4/4` (`100%`)** Precision@4 and **`7/10` (`70%`)** Precision@10, with the interior cleanliness gate automatically flagging glare/residue false positives as `"Raman + AFM"` prior to measurement. See [top_k_raman_candidates_unet.json](outputs/catalogs/top_k_raman_candidates_unet.json).

![Top-K Raman/AFM Verification Candidates](outputs/figures/08_top_k_raman_candidates.png)

## Exfoliation Yield Optimization ("Improve" Stage)

> **Data Provenance Note:** The open-source Zenodo 2DMatGMM dataset (`10.5281/zenodo.8042835`) provides optical microscopy frames and semantic layer masks, not cleanroom exfoliation process logs. Accordingly, [simulated_exfoliation_logs.csv](data/metadata/simulated_exfoliation_logs.csv) (`120` chips, explicitly flagged `is_simulated=True`, `data_source="simulated_calibrated"`) is a physics-inspired synthetic cleanroom dataset calibrated to empirical Zenodo monolayer distributions. Both `aggregate_chip_yield()` (tested directly on real Step 4 catalog chips) and `validate_exfoliation_log_df()` accept real cleanroom CSV logs with zero code changes.

Full analysis and reproducibility logs are in [03_yield_optimization_demo.ipynb](notebooks/03_yield_optimization_demo.ipynb) and [yield_optimization_report.json](data/metadata/yield_optimization_report.json):

- **Zero-leakage 5-fold CV surrogate (`N = 120` chips):** `GradientBoostingRegressor` achieves **`CV R² = 0.830`** (`MAE = 0.070`, `RMSE = 0.100`), outperforming a `RandomForestRegressor` ablation (`CV R² = 0.769`, `MAE = 0.086`).
- **Grouped SHAP attribution (`TreeExplainer`, max local additivity error `1.36e-15`):** Top yield drivers are post-contact bake temperature (`0.1051`, `32.5%`), substrate cleaning (`0.0965`, `29.8%`; `o2_plasma = +0.125` vs `solvent_only = -0.145`), peel speed (`0.0391`, `12.1%`), and relative humidity (`0.0334`, `10.3%`).
- **Optuna TPE Bayesian Optimization (`80` trials, `seed=42`):** Improves predicted yield from observed baseline mean `0.566` (`SD = 0.243`) to **`0.936 ± 0.017`** (`+65.3%` lift over observed mean). All 5 diverse Top-5 recommended cleanroom recipes converge on `o2_plasma` substrate activation, `100–124 °C` post-contact bake, and slow peeling (`0.7–3.9 mm/s`).

![Grouped SHAP Feature Importance](outputs/figures/09_yield_feature_importance_shap.png)
![Bayesian Cleanroom Recipe Optimization](outputs/figures/10_bayesian_recipe_optimization.png)

## Interactive Web Demo & Deployment (`app/demo.py`)

- **Live Web App:** [graphene-flake-pipeline.streamlit.app](https://graphene-flake-pipeline.streamlit.app/)

[app/demo.py](app/demo.py) provides a 3-tab scientific Streamlit dashboard inspired by `flakedemo.uslu.tech`:

- **Tab 1 — Live Flake Inspector & Filterable Flake Gallery:** Bundled with 4 MIT-licensed held-out Zenodo test chips ([app/sample_chips/](app/sample_chips/README.md)) spanning both `blue_teal` and `violet_purple` substrates, plus custom image upload, one-click **Contrast-GMM vs. PyTorch U-Net** switching, RGB optical contrast heatmaps, Top-K Raman/AFM targeting crosshairs, a sortable flake crop gallery, and CSV/JSON catalog downloads.
- **Tab 2 — Exfoliation Yield & Recipe Optimizer:** Real cleanroom CSV uploader, interactive 7-parameter "What-If" yield predictor (`mean ± std`), grouped SHAP importance chart, and live on-demand Optuna Bayesian recipe optimization.
- **Tab 3 — Benchmark & Pipeline Overview:** Live view of held-out 1,362-frame model metrics and pipeline figures.

### Running Locally or in Docker / Hugging Face Spaces

```bash
# Local Streamlit launch
streamlit run app/demo.py

# Docker build & run (compatible with Hugging Face Spaces Docker SDK & AWS App Runner, port 7860)
docker build -t graphene-flake-demo .
docker run -p 7860:7860 \
  -e GRAPHENE_GMM_URL="https://<release-url>/contrast_gmm.joblib" \
  -e GRAPHENE_UNET_URL="https://<release-url>/unet_best.pt" \
  graphene-flake-demo
```

When deploying to **Hugging Face Spaces**, mount trained checkpoints locally under `outputs/checkpoints/` or set `GRAPHENE_GMM_URL` / `GRAPHENE_UNET_URL` (HTTPS-only) to auto-download weights from a GitHub Release on startup.

## Project Structure

```text
graphene-flake-pipeline/
├── app/
│   ├── demo.py               # 3-tab flakedemo-inspired Streamlit inspection & recipe app
│   └── sample_chips/         # 4 curated MIT-licensed held-out Zenodo chips (1.17 MB)
├── configs/                  # YAML experiment, analysis & optimization configs
├── data/
│   ├── raw/                  # Original optical microscopy images & masks (gitignored)
│   ├── processed/            # Normalized images & tiled patches (gitignored)
│   └── metadata/             # Splits, flake stats, benchmark JSONs, simulated logs & yield report
├── notebooks/                # 01 EDA, 02 GMM vs U-Net (Kaggle GPU), 03 Yield Optimization
├── src/graphene_pipeline/    # Reusable Python ML/CV package (zero OpenCV dependency)
│   ├── models/               # Contrast-GMM baseline & PyTorch GrapheneUNet
│   ├── preprocessing.py      # Flat-field correction & relative optical contrast
│   ├── dataset.py            # Foreground-aware patch sampling & D4 augmentations
│   ├── losses.py             # AMP-safe Multi-Class Focal + Soft Dice loss
│   ├── metrics.py            # Streaming pixel confusion matrix & flake PR-AUC
│   ├── analyze.py            # Flake geometry, cleanliness & Raman/AFM ranker
│   └── optimize.py           # Chip yield aggregation, CV surrogate, SHAP & Optuna TPE
├── scripts/                  # CLI scripts (download_data, train, evaluate, infer)
├── outputs/                  # Checkpoints (gitignored), figures (01–10) & flake catalogs
├── tests/                    # Unit & Streamlit AppTest suite (160 passing)
├── Dockerfile                # Lightweight CPU container (port 7860, HF Spaces / AWS ready)
└── .dockerignore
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

# 4. Characterize flakes and rank Top-K Raman/AFM candidates
python scripts/infer.py --config configs/default.yaml --model contrast_gmm --split test --max-images 150 --verify-gt

# 5. Launch the interactive Streamlit inspection & recipe optimizer demo
streamlit run app/demo.py

# 6. Run full unit & Streamlit AppTest test suite (160 tests)
pytest tests -v
```

## Open Dataset Reference

- **2DMatGMM Graphene Microscopy Dataset (MIT License):** [Zenodo DOI 10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835)
