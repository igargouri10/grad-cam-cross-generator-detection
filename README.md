# Grad-CAM Spatial Consistency and Error Association Under Face Dataset Shift

Code and analysis artifacts for the paper of the same title.

**Authors:** Ismail Gargouri ([ORCID 0009-0006-4460-0827](https://orcid.org/0009-0006-4460-0827)), Reda Assif, Tarek Elderini ([ORCID 0000-0003-2099-0614](https://orcid.org/0000-0003-2099-0614)). School of Electrical Engineering and Computer Science, University of North Dakota, Grand Forks, ND, USA.

**Archive:** Zenodo DOI 10.5281/zenodo.24957759 (version 2.1.0). **Citation:** see `CITATION.cff`.

## Abstract

Spatial agreement between saliency maps is sometimes read as evidence that an image classifier is reliable. We test this reading in a retrospective study of two fixed face-classification checkpoints, a compact CNN (CustomCNN) and EfficientNet-B0, trained on real photographs and expert Photoshop manipulations and evaluated on 1,031 Stable Diffusion-labeled and 500 FFHQ-labeled images from a public upload, all verified by SHA-256. EfficientNet-B0's ROC-AUC fell from 0.799 to 0.394. CustomCNN's rose from 0.513 to 0.675 although it labeled every image real at the 0.5 threshold, and retraining showed this gain depends on the run (0.37 to 0.80 over five seeds). Across 72 shared-anchor triplets, none of eight planned Grad-CAM overlap and centroid tests survived Holm correction, but in a post hoc extension two whole-map measures showed that EfficientNet-B0's maps agreed less across datasets (d_z about -0.4). Among its target images, centroid drift correlated negatively with errors for real-labeled images (rho = -0.506) and positively for synthetic-labeled ones (+0.444); without the true label, drift added only 0.010 to a confidence baseline's error-prediction AUROC. Post hoc, both checkpoints' maps passed parameter randomization, and ROAD removal tests favored EfficientNet-B0's maps over random maps except for their top-ranked regions on synthetic-labeled images. The drop in agreement held for Grad-CAM++, LayerCAM, and Integrated Gradients but not Score-CAM, and the opposite-sign drift-error relation, which recurred in two retrained EfficientNet-B0 runs, was specific to Grad-CAM at the final layer. Saliency-based reliability claims need several agreement measures, attribution methods, layers, and training runs, class-specific reporting, and confidence baselines.

## What is in this repository

No face image is included, and the datasets are not redistributed. The repository holds everything needed to reproduce the paper's statistics from saved model outputs:

- `revision/runs/<model>/predictions.csv`: per-image split, label, fake probability, 0.5-threshold decision and SHA-256 of the image file. Image paths are relative to the dataset roots.
- `revision/runs/<model>/cams.npz`: native Grad-CAM arrays in the same row order (56x56 for CustomCNN, 7x7 for EfficientNet-B0). These are coarse saliency maps, not images.
- `revision/runs/<model>/metadata.json`: checkpoint SHA-256, parameter count, target layer, runtime versions.
- `revision/runs/verified_statistics.json`, `revision/runs/spatial_controls.json`, `analysis/threshold_sensitivity.json`: every number reported in the paper.
- `revision/archive/recovered_outputs/splits/`: the train/validation/test/target split manifests; `revision/source_sha256_manifest.csv` and `revision/target_provenance_manifest.csv`: per-image SHA-256 provenance.
- `revision/archive/recovered_outputs/models/`: the two evaluated checkpoints, CustomCNN v3.1 (1.6 MB) and EfficientNet-B0 (49 MB).
- Scripts: `revision/` (inference, analysis, controls, validation, provenance) and `analysis/` (threshold check, figures, and the post-hoc analyses added in v2.1.0; see `analysis/README_extra.md`). `figures/` holds the paper's eight aggregate figures.
- `analysis/results/`: outputs of the v2.1.0 post-hoc analyses (calibration, shift detection, other agreement measures, incremental value of drift, power, drift-reference sensitivity).
- `analysis/images/` and `analysis/results/images/`: the image-based post-hoc checks added in v2.1.0 and their aggregate results (see below and `analysis/images/README.md`).

See `MANIFEST.md` for every file with its size.

## Reproducing the statistics (CPU, about a minute, no images needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python revision/analyze_verified.py          # rewrites revision/runs/verified_statistics.json and derived tables
python revision/spatial_controls.py          # rewrites revision/runs/spatial_controls.json
python revision/validate_revision.py         # consistency checks and the paper's headline values
python analysis/threshold_sensitivity.py revision
python analysis/make_figures.py revision figures
python analysis/extra_analyses.py
python analysis/extra_drift_sensitivity.py
python analysis/make_extra_figures.py figures
```

All random steps use fixed NumPy seeds. With the files in this repository the regenerated statistics match the committed ones to within 1e-9, and the regenerated triplet and pairing tables are byte-identical.

## Re-running inference and Grad-CAM (needs the images and TensorFlow)

1. Download the source dataset, CIPLAB **Real and Fake Face Detection**, Kaggle `ciplab/real-and-fake-face-detection`, version 1 (CC BY-NC-SA 4.0). Its `real_and_fake_face/` folder contains `training_real/` and `training_fake/`.
2. Download the target dataset, Kaggle `philosopher0808/real-vs-ai-generated-faces-dataset`, version 1 (https://www.kaggle.com/datasets/philosopher0808/real-vs-ai-generated-faces-dataset). The paper uses all 1,031 images in `fake/stable_diffusion/` and a specific 500-image subset of `ffhq/`. Copy exactly those images, with hash checks, into the expected layout:
   ```bash
   python revision/stage_target_images.py --kaggle-root PATH/data_source/data_source --ood-root PATH/ood
   ```
3. Optionally confirm provenance: `python revision/verify_provenance.py --cache-source PATH/data_source/data_source --target PATH/ood/data/diffusion_faces --source-root PATH/real_and_fake_face` (this rewrites the two manifests and `provenance_verification.json`).
4. Install `requirements-inference.txt` (Python 3.13, TensorFlow 2.21) and run, for each model:
   ```bash
   python revision/extract_verified.py --model CustomCNN --source-root PATH/real_and_fake_face --ood-root PATH/ood --overwrite
   python revision/extract_verified.py --model EfficientNetB0 --source-root PATH/real_and_fake_face --ood-root PATH/ood --overwrite
   ```
   Then repeat the statistics steps above. Numerical differences of order 1e-5 can occur across TensorFlow backends; `validate_revision.py` allows 2e-5 against the archived predictions.

The archived training runs cannot be recreated exactly, and the paper does not claim they can. The checkpoints are evaluated as fixed artifacts. `analysis/images/exp_f_seeds.py` retrains both architectures with the recipe found in the project's scripts, which shows how much the results vary across runs.

## Image-based post-hoc checks (v2.1.0)

These checks were added after all other results were known and are labeled post hoc in the paper. They need the images, the checkpoints and TensorFlow; `analysis/images/README.md` lists the commands. They ran only after all 2,041 source and 1,531 target images matched their SHA-256 values and the recomputed probabilities and Grad-CAM maps matched the archived ones (probabilities within 1.5e-6, all decisions and empty maps identical).

| Check | Main result |
|---|---|
| Parameter randomization (cascading and independent, 400 images) | Re-initializing the output layer alone drops the median Spearman correlation between original and randomized maps to 0.03 (CustomCNN) and -0.07 (EfficientNet-B0), below the value for two different images |
| Removal tests vs a random map (deletion, insertion, ROAD; Holm over 32 tests) | ROAD favors EfficientNet-B0's maps in every subset except MoRF on SD-labeled images (+0.005 [-0.012, 0.021]); deletion and insertion disagree; CustomCNN's probabilities barely move |
| Grad-CAM++, LayerCAM, Score-CAM, Integrated Gradients, earlier EfficientNet-B0 layers | Lower cross-dataset agreement holds for Grad-CAM++, LayerCAM and Integrated Gradients, not for Score-CAM; the opposite-sign drift-error relation appears only with Grad-CAM at `top_conv` |
| pHash/dHash near-duplicate audit (no face recognition) | 30 pairs; excluding the 5 leaked source-test images changes source-test ROC-AUC by at most 0.002 |
| Retraining (CustomCNN seeds 1-5, EfficientNet-B0 seeds 1-2) | CustomCNN target ROC-AUC 0.37 to 0.80; EfficientNet-B0 target ROC-AUC 0.34 and 0.37, with the lower agreement and the drift reversal reproduced |

Only aggregate statistics are committed. Per-image outputs of these checks (maps from other methods, randomized-model maps, near-duplicate pair lists, retrained checkpoints) stay in a local working directory because they are derived from face images.

## Data terms and ethics

The images are not redistributed. CIPLAB is distributed under CC BY-NC-SA 4.0. The target upload declares an MIT license, which cannot override the terms of the original images; FFHQ images carry individual Flickr licenses permitting non-commercial use, and the FFHQ maintainers ask that the data not be used to develop facial-recognition technology. The study is a secondary analysis of public data with no interaction with people and no attempt to identify anyone; the near-duplicate audit compares image hashes only.

## Licenses

Code: MIT (`LICENSE`). Data artifacts, figures and checkpoints: CC BY-NC-SA 4.0 (`LICENSE.data`), to stay compatible with the source-data terms.
