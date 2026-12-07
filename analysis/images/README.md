# Image-based post-hoc checks (v2.1.0, December 2026)

These scripts need the images, the two checkpoints, and TensorFlow (`requirements-inference.txt`, plus `scikit-image`, `statsmodels` and `matplotlib`). They were added after every result in the main analysis was known and are labeled post hoc in the paper. Every random step uses a fixed seed.

Per-image outputs (maps from other attribution methods, randomized-model maps, near-duplicate pair lists, retrained checkpoints) are written to a local working directory (`--work`) and are **not** part of this repository: they are derived from face images. Only aggregate statistics are committed, in `analysis/results/images/`. No image, overlay or per-image map is produced for the paper; the two figures show aggregate statistics only.

Run with `python -I` from the repository root. `PATH/archive` is the folder that contains CIPLAB's `real_and_fake_face/`; `PATH/data_source/data_source` is the root of the Kaggle target upload; `WORK` is any local folder.

| Step | Script | Output in `analysis/results/images/` | What it does |
|---|---|---|---|
| 0a | `step0_provenance.py --source-root PATH/archive --kaggle-root PATH/data_source/data_source --work WORK` | `step0_provenance.json` | Checks the SHA-256 of all 2,041 source images in the split files and all 1,531 target images, and stages the target images in WORK |
| 0b | `step0_reproduce.py --source-root PATH/archive --work WORK` | `step0_reproduction.json` | Recomputes probabilities and Grad-CAM for both checkpoints and compares them with `revision/runs/`; stops unless every probability is within 1e-3 and every nonempty map correlates above 0.999 |
| A | `exp_a_sanity.py` | `exp_a_sanity.json` | Cascading and independent parameter randomization (Adebayo et al. 2018) on 400 images, 3 draws; Spearman and SSIM between original and randomized maps |
| B | `exp_b_faithfulness.py` (uses `road.py`) | `exp_b_faithfulness.json` | Deletion, insertion, and ROAD MoRF/LeRF with noisy linear imputation, Grad-CAM vs a random map and a central Gaussian map, by subset; Holm over 32 tests |
| C, D | `extract_methods.py --model M [--scorecam]`, then `exp_cd_analysis.py --work WORK` | `exp_cd_methods.json`, `exp_cd_methods_summary.csv` | Grad-CAM++, LayerCAM, Score-CAM (688-image subset), Integrated Gradients, and Grad-CAM/LayerCAM at `block5c_add` (14x14) and `block3b_add` (28x28) of EfficientNet-B0; the 18 seed-0 agreement tests (Holm within each method) and the drift-error correlations, using the code of `analysis/extra_analyses.py`. The Grad-CAM row must reproduce the published values |
| E | `exp_e_near_duplicates.py` | `exp_e_near_duplicates.json` | 64-bit pHash and dHash (mirror-invariant) for all 3,572 images; near-duplicate rule fixed in advance (both Hamming distances <= 8); counts by split pair; source-test ROC-AUC without leaked images. No face recognition |
| F | `exp_f_seeds.py --model M --seeds ...` | `exp_f_seeds_<model>.json` | Retrains each architecture from scratch with the recovered recipe and evaluates it like the archived checkpoints |
| | `make_image_figures.py figures`, `make_image_tables.py PATH/appendix.tex` | `figures/fig7_*`, `figures/fig8_*` | Paper figures 7-8 and the appendix tables |

`camlib.py` holds the shared preprocessing, target score and Grad-CAM definition, copied from `revision/extract_verified.py`.

Reproduction on the second machine (macOS arm64 CPU, Python 3.13, TensorFlow 2.21.0, Keras 3.14.0): every probability within 1.5e-6 of the archived value, all 2,144 decisions and all 50 empty maps identical, minimum per-image map correlation 0.99999.
