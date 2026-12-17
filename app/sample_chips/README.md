# Curated Held-Out Sample Microscopy Chips

This directory bundles four representative, held-out `1920 × 1200` bright-field optical microscopy frames (`20×` objective, `0.387 µm/px`) so the interactive Streamlit demo (`app/demo.py`) works out-of-the-box on fresh clones, Docker containers, and Hugging Face Spaces without downloading the full raw Zenodo archive.

## Source & License Attribution

- **Dataset:** 2DMatGMM / Graphene on SiO₂/Si Optical Microscopy Dataset (official `test` split)
- **Zenodo DOI:** [`10.5281/zenodo.8042835`](https://doi.org/10.5281/zenodo.8042835)
- **License:** MIT License (all four bundled frames are unmodified held-out test images from the original Zenodo release)

## Bundled Test Chips (`1.17 MB` total)

| Bundled Filename | Original Zenodo Test Image ID | Substrate Regime | Median Bare SiO₂ RGB | GT Layers Present | Highlights | Size |
| :--- | :--- | :--- | :---: | :---: | :--- | ---: |
| `chip_01_blue_teal_1l.jpg` | `6971953e-cb57-4da7-9d80-dbce30432e7d` | `blue_teal` | `(46, 115, 91)` | `1L` | Isolated clean `1L` monolayer (~477 µm², Raman priority `0.902`) | `290.2 KB` |
| `chip_02_blue_teal_multilayer.jpg` | `96a0be62-4bb7-4708-bbf9-c4f3f42be618` | `blue_teal` | `(46, 115, 91)` | `1L, 2L, 3L, 4L` | Multi-layer crystal field spanning all 4 classes + large clean `1L` (~493 µm²) | `307.8 KB` |
| `chip_03_violet_purple_1l.jpg` | `0033f5ff-4472-4bb5-bbb5-e9447177f87f` | `violet_purple` | `(118, 107, 171)` | `1L, 2L, 3L` | Step 4 Rank #1 Raman candidate (~421 µm² `1L`, cleanliness `0.86`, priority `0.943`) | `309.3 KB` |
| `chip_04_violet_purple_multilayer.jpg` | `cc0438a2-3cae-4bc4-b4a5-980ff0febbff` | `violet_purple` | `(65, 61, 112)` | `1L, 2L, 3L, 4L` | Rich multi-layer test frame (Figures 04 & 07 Panel C1; 8 detected flakes across `1L`–`4L`) | `288.3 KB` |

All four frames belong strictly to the held-out official test split (`1,362` images) and were never seen during model fitting, hyperparameter selection, or U-Net training.
