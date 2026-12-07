# Grad-CAM Spatial Consistency and Error Association Under Face Dataset Shift

Code and analysis artifacts for the paper of the same title.

**Authors:** Ismail Gargouri ([ORCID 0009-0006-4460-0827](https://orcid.org/0009-0006-4460-0827)), Reda Assif, Tarek Elderini ([ORCID 0000-0003-2099-0614](https://orcid.org/0000-0003-2099-0614)). School of Electrical Engineering and Computer Science, University of North Dakota, Grand Forks, ND, USA.

**Archive:** Zenodo DOI 10.5281/zenodo.24913239 (version 2.0.0). **Citation:** see `CITATION.cff`.

## Abstract

Spatial agreement between saliency maps is sometimes read as evidence that an image classifier is reliable. We test this reading in a retrospective study of two fixed face-classification checkpoints, a compact convolutional network (CustomCNN) and EfficientNet-B0. The source data are real photographs and expert Photoshop manipulations; the target data are 1,031 images labeled Stable Diffusion and 500 images labeled FFHQ by a public dataset uploader, all matched by SHA-256 to the recovered download. We recomputed predictions and Grad-CAM maps with identical preprocessing, compared 72 disjoint shared-anchor image triplets, and measured centroid drift against a validation-only reference. EfficientNet-B0's ROC-AUC fell from 0.799 to 0.394. CustomCNN's rose from 0.513 to 0.675 even though it labeled every image real at the 0.5 threshold. None of the eight spatial-comparison tests survived Holm correction, and across 100 pairing seeds the sign of the overlap difference changed for both checkpoints. Among EfficientNet-B0 target images, drift correlated negatively with errors for real-labeled images (rho = -0.506) and positively for synthetic-labeled images (rho = +0.444), so the pooled correlation (+0.154) hides two opposite relations. Pooled saliency associations and overlap scores therefore need class-specific, threshold-aware reporting before they can support reliability claims. The study does not establish a general detector, a causal effect of the generator, or the faithfulness of Grad-CAM.

## What is in this repository

No face image is included, and the datasets are not redistributed. The repository holds everything needed to reproduce the paper's statistics from saved model outputs:

- `revision/runs/<model>/predictions.csv`: per-image split, label, fake probability, 0.5-threshold decision and SHA-256 of the image file. Image paths are relative to the dataset roots.
- `revision/runs/<model>/cams.npz`: native Grad-CAM arrays in the same row order (56x56 for CustomCNN, 7x7 for EfficientNet-B0). These are coarse saliency maps, not images.
- `revision/runs/<model>/metadata.json`: checkpoint SHA-256, parameter count, target layer, runtime versions.
- `revision/runs/verified_statistics.json`, `revision/runs/spatial_controls.json`, `analysis/threshold_sensitivity.json`: every number reported in the paper.
- `revision/archive/recovered_outputs/splits/`: the train/validation/test/target split manifests; `revision/source_sha256_manifest.csv` and `revision/target_provenance_manifest.csv`: per-image SHA-256 provenance.
- `revision/archive/recovered_outputs/models/`: the two evaluated checkpoints, CustomCNN v3.1 (1.6 MB) and EfficientNet-B0 (49 MB).
- Scripts: `revision/` (inference, analysis, controls, validation, provenance) and `analysis/` (threshold check, figures). `figures/` holds the paper's four aggregate figures.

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

Training is not reproducible from this repository, and the paper does not claim it is. The checkpoints are evaluated as fixed artifacts.

## Data terms and ethics

The images are not redistributed. CIPLAB is distributed under CC BY-NC-SA 4.0. The target upload declares an MIT license, which cannot override the terms of the original images; FFHQ images carry individual Flickr licenses permitting non-commercial use, and the FFHQ maintainers ask that the data not be used to develop facial-recognition technology. The study is a secondary analysis of public data with no interaction with people and no attempt to identify anyone.

## Licenses

Code: MIT (`LICENSE`). Data artifacts, figures and checkpoints: CC BY-NC-SA 4.0 (`LICENSE.data`), to stay compatible with the source-data terms.
