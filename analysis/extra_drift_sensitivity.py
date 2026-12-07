"""Post-hoc sensitivity of the drift-error analysis (December 2026 revision).

(a) Error defined at the source-validation Youden threshold instead of 0.5
    (thresholds from analysis/threshold_sensitivity.json; no target label used to choose them).
(b) Drift computed against alternative validation-only references: all nonempty
    validation maps, and real-labeled validation maps only.
Reports within-class Spearman correlations with 2,000-sample percentile bootstrap intervals.

Usage (from the repository root):  python analysis/extra_drift_sensitivity.py
Output: analysis/results/drift_sensitivity.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from extra_analyses import RUNS, OUT, MODELS, load, resized56, centroid, q95

REPO = Path(__file__).resolve().parents[1]
THR = json.loads((REPO / 'analysis' / 'threshold_sensitivity.json').read_text())


def rho_ci(x, e, rng):
    if len(np.unique(e)) < 2:
        return {'rho': None, 'ci': None, 'n': int(len(x)), 'n_errors': int(e.sum())}
    vals = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        r = spearmanr(x[i], e[i]).statistic
        if np.isfinite(r):
            vals.append(r)
    return {'rho': float(spearmanr(x, e).statistic), 'ci': q95(vals), 'n': int(len(x)), 'n_errors': int(e.sum())}


def main():
    rng = np.random.default_rng(606)
    out = {}
    for model in MODELS:
        df, native = load(model)
        h = resized56(native)
        c = centroid(h)
        valid = np.isfinite(c).all(1)
        res = {}
        refs = {'val_fake (published)': (df.split == 'val') & (df.label == 1),
                'val_all': df.split == 'val',
                'val_real': (df.split == 'val') & (df.label == 0)}
        tgt = (df.split == 'ood').to_numpy() & valid
        for thr_name, thr in [('0.5', 0.5), ('val_youden', THR[model]['threshold_val_youden'])]:
            pred = (df.prob_fake.to_numpy() >= thr).astype(int)
            err = (pred != df.label.to_numpy()).astype(int)
            for ref_name, sel in refs.items():
                ref = h[sel.to_numpy() & valid].mean(0)
                rc = centroid(ref[None])[0]
                drift = np.linalg.norm(c - rc, axis=1) / np.sqrt(2)
                key = f'threshold_{thr_name}|reference_{ref_name}'
                res[key] = {lab: rho_ci(drift[tgt & (df.label.to_numpy() == l)], err[tgt & (df.label.to_numpy() == l)], rng)
                            for lab, l in [('FFHQ_labeled', 0), ('SD_labeled', 1)]}
                res[key]['pooled'] = rho_ci(drift[tgt], err[tgt], rng)
                if ref_name.startswith('val_fake'):
                    assert np.abs(drift[valid] - df.drift.to_numpy()[valid]).max() < 1e-6  # float32 vs float64 averaging
        out[model] = res
    (OUT / 'drift_sensitivity.json').write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
