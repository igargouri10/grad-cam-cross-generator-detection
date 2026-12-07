# MANIFEST

Staging copy prepared 6 December 2026. Not a git repository yet; nothing has been pushed or published.

**Files:** 52 (including this one). **Total size:** 74.92 MB excluding MANIFEST.md. Largest file: EfficientNetB0_best.keras (49.3 MB, below GitHub's 100 MB limit; GitHub warns above 50 MB).

| File | Size | Why included |
|---|---|---|
| `.gitignore` | 0.5 kB | Keeps images, datasets, secrets and caches out of git |
| `.zenodo.json` | 3.5 kB | Zenodo deposit metadata |
| `CITATION.cff` | 3.2 kB | Citation metadata (authors, ORCIDs, v1.0.0) |
| `LICENSE` | 1.1 kB | MIT license for code |
| `LICENSE.data` | 1.8 kB | CC BY-NC-SA 4.0 for data artifacts, figures and checkpoints |
| `README.md` | 6.6 kB | Overview, authors, abstract, reproduction and data-access instructions |
| `analysis/make_figures.py` | 6.1 kB | Regenerates the four paper figures from aggregate outputs |
| `analysis/threshold_sensitivity.json` | 1.9 kB | Its output (reported in the paper) |
| `analysis/threshold_sensitivity.py` | 1.2 kB | Post-hoc validation-only Youden threshold check |
| `figures/fig1_mean_gradcam.pdf` | 61.4 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig1_mean_gradcam.png` | 120.2 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig2_pairing_sensitivity.pdf` | 19.6 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig2_pairing_sensitivity.png` | 85.8 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig3_drift_by_class.pdf` | 58.6 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig3_drift_by_class.png` | 94.4 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig4_pool_decomposition.pdf` | 15.3 kB | Paper figure (aggregate maps/plots; no face image) |
| `figures/fig4_pool_decomposition.png` | 75.5 kB | Paper figure (aggregate maps/plots; no face image) |
| `requirements-inference.txt` | 0.3 kB | Pinned packages for re-running inference (TensorFlow 2.21) |
| `requirements.txt` | 0.4 kB | Packages for the statistics, validation and figures |
| `revision/analyze_verified.py` | 5.9 kB | Main statistics: ROC-AUC with bootstrap CIs, paired IoU/centroid tests, Holm, pairing seeds, drift-error correlations |
| `revision/archive/recovered_outputs/models/CustomCNN_v3_1_best.keras` | 1.62 MB | Evaluated CustomCNN v3.1 checkpoint (SHA-256 in metadata.json) |
| `revision/archive/recovered_outputs/models/EfficientNetB0_best.keras` | 49.28 MB | Evaluated EfficientNet-B0 checkpoint (SHA-256 in metadata.json) |
| `revision/archive/recovered_outputs/per_image_predictions.csv` | 354.3 kB | Archived original predictions; validate_revision.py replays against them (paths made relative) |
| `revision/archive/recovered_outputs/splits/ood.csv` | 62.3 kB | Split manifest (paths made relative) |
| `revision/archive/recovered_outputs/splits/test.csv` | 15.7 kB | Split manifest (paths made relative) |
| `revision/archive/recovered_outputs/splits/train.csv` | 72.9 kB | Split manifest (paths made relative) |
| `revision/archive/recovered_outputs/splits/val.csv` | 15.6 kB | Split manifest (paths made relative) |
| `revision/environment_versions.json` | 0.3 kB | Software versions of the original inference run |
| `revision/extract_verified.py` | 4.5 kB | Inference and Grad-CAM from the checkpoints (needs images + TensorFlow) |
| `revision/provenance_verification.json` | 0.2 kB | Result of the provenance audit (1531/1531 matched, no overlaps) |
| `revision/runs/CustomCNN/analysis_per_image.csv` | 417.3 kB | CustomCNN: per-image drift and map validity |
| `revision/runs/CustomCNN/cams.npz` | 20.76 MB | CustomCNN: native Grad-CAM arrays (saliency maps, not images) |
| `revision/runs/CustomCNN/metadata.json` | 0.4 kB | CustomCNN: checkpoint hash, layer, versions |
| `revision/runs/CustomCNN/pairing_sensitivity.csv` | 8.9 kB | CustomCNN: 100-seed pairing results |
| `revision/runs/CustomCNN/predictions.csv` | 362.6 kB | CustomCNN: per-image probabilities, decisions, SHA-256 (paths made relative) |
| `revision/runs/CustomCNN/triplets_seed0.csv` | 10.1 kB | CustomCNN: seed-0 pairing manifest |
| `revision/runs/EfficientNetB0/analysis_per_image.csv` | 414.9 kB | EfficientNetB0: per-image drift and map validity |
| `revision/runs/EfficientNetB0/cams.npz` | 142.6 kB | EfficientNetB0: native Grad-CAM arrays (saliency maps, not images) |
| `revision/runs/EfficientNetB0/metadata.json` | 0.4 kB | EfficientNetB0: checkpoint hash, layer, versions |
| `revision/runs/EfficientNetB0/pairing_sensitivity.csv` | 8.8 kB | EfficientNetB0: 100-seed pairing results |
| `revision/runs/EfficientNetB0/predictions.csv` | 362.6 kB | EfficientNetB0: per-image probabilities, decisions, SHA-256 (paths made relative) |
| `revision/runs/EfficientNetB0/triplets_seed0.csv` | 10.1 kB | EfficientNetB0: seed-0 pairing manifest |
| `revision/runs/spatial_controls.json` | 1.6 kB | Spatial-control results in the paper |
| `revision/runs/verified_statistics.json` | 7.8 kB | Numerical basis of the paper |
| `revision/source_sha256_manifest.csv` | 244.1 kB | SHA-256 of every source image by split (paths made repo-relative) |
| `revision/spatial_controls.py` | 2.0 kB | Resolution and translation controls |
| `revision/stage_target_images.py` | 1.1 kB | New helper: copies the exact 1,531 target images from a Kaggle download, hash-checked |
| `revision/target_provenance_manifest.csv` | 178.9 kB | SHA-256 and Kaggle-relative path of every target image |
| `revision/validate_revision.py` | 3.5 kB | Consistency checks; manuscript-text check replaced by a check of the paper's headline values (the manuscript file is not in the repo) |
| `revision/validation_report.json` | 0.4 kB | Output of validate_revision.py (regenerated in staging, all PASS) |
| `revision/verify_provenance.py` | 1.8 kB | SHA-256 provenance and duplicate audit; added --source-root so it runs from repo-relative paths |
| `MANIFEST.md` | (this file) | This file |

## Excluded and why

- **All face images and datasets** (CIPLAB, the Kaggle target upload, FFHQ): not ours to redistribute; README explains how to download them and `stage_target_images.py` rebuilds the exact subset by SHA-256.
- **Image-derived per-image panels and thumbnails**: `archive/recovered_outputs/qualitative_panels/*.png` (Grad-CAM overlays on faces), `figures/fig1_real_vs_fake.png`, `fig4_gradcam_panel.png`, and the other May-2026 figures from the superseded framing.
- **Course notebook** `DATA_532_Final_Project_Program_...ipynb` (1.1 MB, outputs embed images) and the superseded pipelines (`paper_pipeline_v2/v3.py`, `generate_qualitative_panels.py`, `diagnose_ood_fake.py`, etc.): not used for any number in the current paper.
- **Obsolete CustomCNN_best.keras** (533 MB): exceeds 100 MB and is not the evaluated checkpoint. The two evaluated checkpoints (1.6 MB and 49.3 MB) are included; their SHA-256 values are in `revision/runs/<model>/metadata.json`.
- **Superseded archive outputs** (`all_results.json`, `rq3_per_image_*.csv`, `region_consistency_pairs_*.csv`, phash JSONs, training histories, confusion-matrix and curve PNGs, `id_reference_heatmap_*.npy`): belong to the withdrawn May analysis.
- **Manuscript drafts, build scripts** (`build_manuscript.py`, `package_revision.py`), the IEEE template, `audit/`, `submission/`, `.tmp` files, lock files, `__pycache__`, `.git` history.

## Changes made in staging (sources in the workspace were not modified)

- Absolute Windows paths (`C:\Users\<user>\.cache\kagglehub\...` and `C:/Users/<user>/Documents/.../code/`) stripped from every CSV; backslashes normalized to `/`. Paths are now relative to the dataset roots (`real_and_fake_face/...`, `data/diffusion_faces/...`). `grep` for `C:\`, `C:/`, `/Users/`, `igarg` (outside the GitHub URL), `kagglehub`, `ismailgargouri` returns nothing.
- `validate_revision.py`: the check against `../submission/Manuscript_revised.md` was replaced by a check of the paper's headline values and the Holm result.
- `verify_provenance.py`: `--source-root` added; target paths written with `/`.
- Secret scan (`key|token|secret|password|api|bearer|ghp_`): only the `.gitignore` comments match. No e-mail address appears in any file.

## Verification run

From a copy of this folder (Python 3.9.6, numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, scikit-learn 1.6.1): `analyze_verified.py`, `spatial_controls.py`, `validate_revision.py` (4/4 PASS), `threshold_sensitivity.py`, `make_figures.py` all ran. All 260 values in the three result JSONs matched the staged files to within 1e-9; the triplet, pairing and per-image analysis CSVs were byte-identical. Inference (`extract_verified.py`) was not run: it needs the images and TensorFlow.
