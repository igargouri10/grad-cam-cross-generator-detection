# Post-hoc analyses added in v2.1.0 (December 2026)

These scripts use only the saved artifacts in `revision/runs/`: per-image probabilities, native Grad-CAM arrays, and `analysis_per_image.csv`. They do not need images, checkpoints or TensorFlow. Every random step has a fixed seed. Each script first reproduces published values from `verified_statistics.json` and stops if they disagree. All results are post hoc and are labeled that way in the paper.

Run the scripts from the repository root, with the packages in `requirements.txt` (including statsmodels) installed:

```
python analysis/extra_analyses.py           # about 10 minutes, mostly earth mover's distance over 100 pairing seeds
python analysis/extra_drift_sensitivity.py  # imports helpers from extra_analyses.py
python analysis/make_extra_figures.py figures
```

The scripts cover these analyses:

| Analysis | Script, output key | What it reports |
|---|---|---|
| Calibration under shift | `extra_analyses.py`, `calibration` | ECE (15 equal-width bins) and Brier score for validation, source test and target, with class-stratified bootstrap CIs (2,000 replicates); reliability bins in `results/reliability_bins.csv` |
| Shift-detection baseline | `ood_detection` | ROC-AUC of 1 - MSP and of drift for separating target from source-test images, the bootstrap CI of their difference, and the cross-validated ROC-AUC of MSP alone and with drift |
| Headline effects with CIs | `auc_effects` | Change in ROC-AUC from source to target, pool-decomposition ROC-AUCs, class-wise recall and mean probability, and the difference between the two within-class drift-error correlations |
| Other agreement measures | `spatial_alt_metrics_seed0`, `spatial_alt_metrics_pairing_sensitivity`, `map_concentration` | For the seed-0 triplets: map Spearman correlation, top-5/10/20% IoU on the native grid, and earth mover's distance on a 7x7 grid. Each gets the mean paired difference and d_z with bootstrap CIs, a sign-flip p-value, and Holm-adjusted p-values over the 10 new tests and over all 18 tests (using the published p-values for the original 8). Also reported: results over pairing seeds 0-99 and normalized map entropy by subset |
| Incremental value of drift | `incremental_error_prediction` | Logistic models of the 0.5-threshold error, with and without drift, in two views. In the deployment view the predicted label is known; in the oracle view the true class is known. Each gets 20x repeated stratified 5-fold out-of-fold ROC-AUC, a bootstrap CI of the gain, and an in-sample likelihood-ratio test |
| Power | `power` | Minimum detectable d_z at 80% power (paired t approximation) at alpha = 0.05 and at the strictest Holm step for 8 and 18 tests, and the number of triplets needed to detect the observed effect |
| Drift-reference and threshold sensitivity | `extra_drift_sensitivity.py`, `results/drift_sensitivity.json` | Within-class drift-error Spearman correlations for three validation-only references, at threshold 0.5 and at the validation Youden threshold |

`make_extra_figures.py` writes `figures/fig5_spatial_effects.*` (standardized effects for all 18 agreement tests) and `figures/fig6_reliability.*` (reliability diagrams). No face image is used or produced.

The image-based checks of v2.1.0 (parameter randomization, removal tests, other attribution methods and layers, near-duplicate audit, retraining) need the images and TensorFlow; see `analysis/images/README.md`.
