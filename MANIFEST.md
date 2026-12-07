# MANIFEST

Staging copy prepared 6 December 2026; v2.1.0 additions (post-hoc analyses, figures 5-6) added the same day; image-based post-hoc checks (`analysis/images/`, `analysis/results/images/`, figures 7-8) added 7 December 2026. Not a git repository yet; nothing has been pushed or published.

**Files:** 92 (including this one). **Total size:** 76.14 MB excluding MANIFEST.md. Largest file: EfficientNetB0_best.keras (49.3 MB, below GitHub's 100 MB limit; GitHub warns above 50 MB).

| File | Size | Why included |
|---|---|---|
| `.gitignore` | 0.5 kB | Keeps images, datasets, secrets and caches out of git |
| `.zenodo.json` | 3.2 kB | Zenodo deposit metadata |
| `CITATION.cff` | 3.4 kB | Citation metadata (authors, ORCIDs, v2.1.0) |
| `LICENSE` | 1.1 kB | MIT license for code |
| `LICENSE.data` | 1.8 kB | CC BY-NC-SA 4.0 for data artifacts, figures and checkpoints |
| `README.md` | 9.4 kB | Overview, authors, abstract, reproduction and data-access instructions |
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
| `analysis/README_extra.md` | 3.4 kB | How to run the v2.1.0 post-hoc analyses |
| `analysis/extra_analyses.py` | 20.7 kB | Post-hoc: calibration, shift detection, other agreement measures, incremental value, power |
| `analysis/extra_drift_sensitivity.py` | 3.0 kB | Post-hoc: drift-reference and threshold sensitivity |
| `analysis/make_extra_figures.py` | 4.5 kB | Figures 5 and 6 (aggregate; no face image) |
| `analysis/results/drift_sensitivity.json` | 7.3 kB | Post-hoc analysis output (v2.1.0) |
| `analysis/results/extra_analyses.json` | 37.8 kB | Post-hoc analysis output (v2.1.0) |
| `analysis/results/pairing_sensitivity_altmetrics_CustomCNN.csv` | 11.2 kB | Post-hoc analysis output (v2.1.0) |
| `analysis/results/pairing_sensitivity_altmetrics_EfficientNetB0.csv` | 10.8 kB | Post-hoc analysis output (v2.1.0) |
| `analysis/results/reliability_bins.csv` | 2.9 kB | Post-hoc analysis output (v2.1.0) |
| `analysis/results/spatial_alt_metrics_seed0.csv` | 5.7 kB | Post-hoc analysis output (v2.1.0) |
| `figures/fig5_spatial_effects.pdf` | 22.1 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig5_spatial_effects.png` | 116.0 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig6_reliability.pdf` | 20.7 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig6_reliability.png` | 148.3 kB | Paper figure (aggregate plots; no face image) |
| `requirements-inference.txt` | 0.4 kB | Pinned packages for re-running inference (TensorFlow 2.21) and the image-based checks |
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
| `analysis/images/README.md` | 3.5 kB | How to run the image-based post-hoc checks (v2.1.0) |
| `analysis/images/camlib.py` | 4.9 kB | Shared preprocessing, target score, Grad-CAM, Grad-CAM++ and LayerCAM (copied definitions from revision/extract_verified.py) |
| `analysis/images/exp_a_sanity.py` | 7.4 kB | Post-hoc: cascading and independent parameter randomization |
| `analysis/images/exp_b_faithfulness.py` | 7.9 kB | Post-hoc: deletion, insertion and ROAD vs random and central maps |
| `analysis/images/exp_cd_analysis.py` | 10.0 kB | Post-hoc: 18 agreement tests and drift-error correlations for every method and layer |
| `analysis/images/exp_e_near_duplicates.py` | 7.5 kB | Post-hoc: pHash/dHash near-duplicate audit (no face recognition; pair list stays local) |
| `analysis/images/exp_f_seeds.py` | 8.4 kB | Post-hoc: retraining with several seeds (checkpoints stay local) |
| `analysis/images/extract_methods.py` | 6.4 kB | Post-hoc: Grad-CAM++, LayerCAM, Score-CAM, Integrated Gradients, earlier layers (per-image maps stay local) |
| `analysis/images/make_image_figures.py` | 7.0 kB | Figures 7 and 8 (aggregate; no face image) |
| `analysis/images/make_image_tables.py` | 10.1 kB | Appendix tables of the image-based checks |
| `analysis/images/road.py` | 2.6 kB | ROAD noisy linear imputation (MoRF/LeRF) |
| `analysis/images/step0_provenance.py` | 3.7 kB | Image-based check 0a: SHA-256 verification of all source and target images |
| `analysis/images/step0_reproduce.py` | 3.7 kB | Image-based check 0b: reproduction gate for probabilities and Grad-CAM maps |
| `analysis/results/images/exp_a_sanity.json` | 35.7 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_b_faithfulness.json` | 55.0 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_cd_methods.json` | 98.2 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_cd_methods_summary.csv` | 25.1 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_e_near_duplicates.json` | 3.4 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_f_seeds_CustomCNN.json` | 12.8 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/exp_f_seeds_EfficientNetB0.json` | 5.4 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/step0_provenance.json` | 0.6 kB | Image-based post-hoc check output (aggregate only) |
| `analysis/results/images/step0_reproduction.json` | 1.1 kB | Image-based post-hoc check output (aggregate only) |
| `figures/fig7_sanity_faithfulness.pdf` | 34.9 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig7_sanity_faithfulness.png` | 254.0 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig8_method_robustness.pdf` | 38.5 kB | Paper figure (aggregate plots; no face image) |
| `figures/fig8_method_robustness.png` | 134.4 kB | Paper figure (aggregate plots; no face image) |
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
