"""Post-hoc analyses added in the December 2026 revision (v2.1.0).

All inputs are saved artifacts in revision/runs/ (per-image probabilities, native
Grad-CAM arrays, analysis_per_image.csv, verified_statistics.json). No image and no
model is loaded. Every random step uses a fixed seed.

Usage (from the repository root):
    python analysis/extra_analyses.py
Outputs: analysis/results/extra_analyses.json and analysis/results/*.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linprog
from scipy.stats import spearmanr, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.power import TTestPower

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / 'revision' / 'runs' if (REPO / 'revision' / 'runs').exists() else REPO / 'runs'
OUT = REPO / 'analysis' / 'results'
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['CustomCNN', 'EfficientNetB0']
N_BOOT = 2000
VERIFIED = json.loads((RUNS / 'verified_statistics.json').read_text())


def q95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def strat_boot_idx(y, rng):
    """Class-stratified bootstrap indices."""
    return np.concatenate([rng.choice(np.flatnonzero(y == c), (y == c).sum(), replace=True) for c in np.unique(y)])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    prev = 0.0
    for i, j in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - i) * p[j]))
        adj[j] = prev
    return adj.tolist()


def load(model):
    df = pd.read_csv(RUNS / model / 'analysis_per_image.csv')
    native = np.load(RUNS / model / 'cams.npz')['heatmaps'].astype(np.float64)
    return df, native


# ---------------------------------------------------------------- 1. calibration
def ece(y, p, bins=15):
    """Expected calibration error of the fake-class probability (equal-width bins)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({'bin_lo': edges[b], 'bin_hi': edges[b + 1], 'n': int(m.sum()),
                         'mean_prob': float(p[m].mean()), 'frac_fake': float(y[m].mean())})
    return rows


def calibration(model, df):
    rng = np.random.default_rng(101)
    res = {}
    rel = []
    for split in ['val', 'test', 'ood']:
        d = df[df.split == split]
        y = d.label.to_numpy()
        p = d.prob_fake.to_numpy()
        stats = {'n': len(d), 'ece15': ece(y, p), 'brier': float(np.mean((p - y) ** 2)),
                 'mean_prob_fake': float(p.mean()), 'frac_fake': float(y.mean())}
        be, bb = [], []
        for _ in range(N_BOOT):
            i = strat_boot_idx(y, rng)
            be.append(ece(y[i], p[i]))
            bb.append(np.mean((p[i] - y[i]) ** 2))
        stats['ece15_ci'] = q95(be)
        stats['brier_ci'] = q95(bb)
        # Brier of a constant forecast equal to the domain's own fake prevalence (reference)
        stats['brier_prevalence_reference'] = float(y.mean() * (1 - y.mean()))
        res[split] = stats
        for r in reliability(y, p):
            rel.append({'model': model, 'split': split, **r})
    return res, rel


# ------------------------------------------- 2. bootstrap CIs for headline effects
def auc_effects(model, df):
    rng = np.random.default_rng(202)
    out = {}
    src = df[df.split == 'test']
    tgt = df[df.split == 'ood']
    ys, ps = src.label.to_numpy(), src.prob_fake.to_numpy()
    yt, pt = tgt.label.to_numpy(), tgt.prob_fake.to_numpy()
    diffs = []
    for _ in range(N_BOOT):
        i = strat_boot_idx(ys, rng)
        j = strat_boot_idx(yt, rng)
        diffs.append(roc_auc_score(yt[j], pt[j]) - roc_auc_score(ys[i], ps[i]))
    out['auc_change_target_minus_source'] = {
        'estimate': float(roc_auc_score(yt, pt) - roc_auc_score(ys, ps)), 'ci': q95(diffs)}
    # Pool decomposition with stratified intervals
    pools = {}
    for real in ['test', 'ood']:
        for fake in ['test', 'ood']:
            d = df[((df.split == real) & (df.label == 0)) | ((df.split == fake) & (df.label == 1))]
            y, p = d.label.to_numpy(), d.prob_fake.to_numpy()
            b = [roc_auc_score(y[i], p[i]) for i in (strat_boot_idx(y, rng) for _ in range(N_BOOT))]
            pools[f'real_{real}_fake_{fake}'] = {'auc': float(roc_auc_score(y, p)), 'ci': q95(b)}
    out['pool_auc'] = pools
    # Class-stratified recall at 0.5 and mean fake probability, with intervals
    cls = {}
    for split in ['test', 'ood']:
        for lab in [0, 1]:
            d = df[(df.split == split) & (df.label == lab)]
            c = d.correct.to_numpy().astype(float)
            p = d.prob_fake.to_numpy()
            bi = [rng.integers(0, len(d), len(d)) for _ in range(N_BOOT)]
            cls[f'{split}_label{lab}'] = {
                'n': len(d), 'recall_at_0.5': float(c.mean()), 'recall_ci': q95([c[i].mean() for i in bi]),
                'mean_prob_fake': float(p.mean()), 'mean_prob_ci': q95([p[i].mean() for i in bi])}
    out['class_stratified'] = cls
    # Difference between the two within-class drift-error correlations (EfficientNet-B0 only)
    d = df[(df.split == 'ood') & df.valid_cam]
    e = 1 - d.correct.to_numpy()
    if all(len(np.unique(e[d.label.to_numpy() == l])) == 2 for l in [0, 1]):
        g = [d.label.to_numpy() == l for l in [0, 1]]
        x = d.drift.to_numpy()
        vals = []
        for _ in range(N_BOOT):
            r = []
            for m in g:
                ii = rng.choice(np.flatnonzero(m), m.sum(), replace=True)
                r.append(spearmanr(x[ii], e[ii]).statistic)
            vals.append(r[1] - r[0])
        est = spearmanr(x[g[1]], e[g[1]]).statistic - spearmanr(x[g[0]], e[g[0]]).statistic
        out['drift_rho_SD_minus_FFHQ'] = {'estimate': float(est), 'ci': q95(vals)}
    return out


# ------------------------------------------------- 3. alternative spatial metrics
def triplets(df, seed):
    """Identical construction to revision/analyze_verified.py."""
    idx = np.flatnonzero((df.split == 'test') & (df.label == 1))
    target = np.flatnonzero((df.split == 'ood') & (df.label == 1))
    rng = np.random.default_rng(seed)
    ids = rng.permutation(idx)
    a, b = ids[:72], ids[72:144]
    t = rng.choice(target, 72, replace=False)
    return a, b, t


def pool7(h):
    """Average-pool a map to the 7x7 grid (CustomCNN 56x56 -> 8x8 blocks; 7x7 unchanged)."""
    s = h.shape[-1]
    if s == 7:
        return h
    k = s // 7
    return h.reshape(h.shape[0], 7, k, 7, k).mean((2, 4))


_yy, _xx = np.indices((7, 7))
_P = np.stack([_xx.ravel(), _yy.ravel()], 1) / 6.0
_COST = np.linalg.norm(_P[:, None] - _P[None], axis=2) / np.sqrt(2)
_A_EQ = None


def emd7(u, v):
    """Earth mover's distance between two 7x7 mass distributions (unit-square ground metric / sqrt 2)."""
    global _A_EQ
    n = 49
    if _A_EQ is None:
        rows = np.kron(np.eye(n), np.ones(n))
        cols = np.kron(np.ones(n), np.eye(n))
        _A_EQ = np.vstack([rows, cols])
    u = u.ravel() / u.sum()
    v = v.ravel() / v.sum()
    r = linprog(_COST.ravel(), A_eq=_A_EQ[:-1], b_eq=np.concatenate([u, v])[:-1], bounds=(0, None), method='highs')
    return float(r.fun)


def topk_mask(h, frac):
    flat = h.reshape(h.shape[0], -1)
    k = int(np.ceil(frac * flat.shape[1]))
    order = np.argsort(-flat, axis=1, kind='stable')[:, :k]
    m = np.zeros_like(flat, bool)
    np.put_along_axis(m, order, True, axis=1)
    return m


def spatial_metrics(native, pooled, u, v):
    """Return dict metric -> per-pair values (nan where undefined)."""
    res = {}
    fu, fv = native[u].reshape(len(u), -1), native[v].reshape(len(v), -1)
    res['spearman_map'] = np.array([spearmanr(x, y).statistic if x.std() > 0 and y.std() > 0 else np.nan for x, y in zip(fu, fv)])
    for frac in [0.05, 0.10, 0.20]:
        mu, mv = topk_mask(native[u], frac), topk_mask(native[v], frac)
        res[f'topk_iou_{int(frac * 100)}'] = (mu & mv).sum(1) / np.maximum((mu | mv).sum(1), 1)
    res['emd_7x7'] = np.array([emd7(pooled[i], pooled[j]) for i, j in zip(u, v)])
    return res


DISTANCE_METRICS = {'emd_7x7', 'centroid'}


def sign_flip(d, rng, n_perm=20000):
    null = np.mean(d * rng.choice([-1, 1], (n_perm, len(d))), axis=1)
    return float((1 + (np.abs(null) >= abs(d.mean())).sum()) / (n_perm + 1))


def paired_stats(d, rng):
    d = d[np.isfinite(d)]
    n = len(d)
    boot_idx = rng.integers(0, n, (10000, n))
    boot = d[boot_idx].mean(1)
    sd = d.std(ddof=1)
    dz_boot = d[boot_idx].mean(1) / d[boot_idx].std(1, ddof=1)
    return {'n': n, 'mean_diff': float(d.mean()), 'ci': q95(boot), 'sd_diff': float(sd),
            'cohen_dz': float(d.mean() / sd), 'dz_ci': q95(dz_boot), 'p_signflip': sign_flip(d, rng)}


def map_entropy(native):
    flat = native.reshape(native.shape[0], -1)
    s = flat.sum(1, keepdims=True)
    p = np.where(s > 0, flat / np.where(s > 0, s, 1), 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = -(np.where(p > 0, p * np.log(p), 0)).sum(1)
    return np.where(s[:, 0] > 0, h / np.log(flat.shape[1]), np.nan)


def resized56(native):
    return np.stack([np.asarray(Image.fromarray(a.astype(np.float32)).resize((56, 56), Image.Resampling.BILINEAR)) for a in native]).astype(np.float64)


def centroid(h):
    yy, xx = np.indices(h.shape[1:])
    mass = h.sum((1, 2))
    return np.stack([(h * xx).sum((1, 2)), (h * yy).sum((1, 2))], 1) / np.where(mass > 0, mass, np.nan)[:, None] / (h.shape[1] - 1)


def spatial(model, df, native):
    rng = np.random.default_rng(303)
    valid = native.sum((1, 2)) > 0
    pooled = pool7(native)
    h56 = resized56(native)
    c56 = centroid(h56)
    # seed-0 triplets, complete only (same rule as the original analysis)
    a, b, t = triplets(df, 0)
    ok = valid[a] & valid[b] & valid[t]
    a, b, t = a[ok], b[ok], t[ok]
    w = spatial_metrics(native, pooled, a, b)
    x = spatial_metrics(native, pooled, a, t)
    # original metrics, recomputed as a consistency check against verified_statistics.json
    for tau in [.3, .5, .7]:
        m = h56 >= tau
        def iou(u, v):
            return (m[u] & m[v]).sum((1, 2)) / np.maximum((m[u] | m[v]).sum((1, 2)), 1)
        w[f'iou_{tau}'] = iou(a, b)
        x[f'iou_{tau}'] = iou(a, t)
    w['centroid'] = np.linalg.norm(c56[a] - c56[b], axis=1) / np.sqrt(2)
    x['centroid'] = np.linalg.norm(c56[a] - c56[t], axis=1) / np.sqrt(2)
    rows = {}
    for k in w:
        d = x[k] - w[k]
        r = paired_stats(d, rng)
        r.update(within=float(np.nanmean(w[k])), cross=float(np.nanmean(x[k])),
                 direction='higher = less agreement across datasets' if k in DISTANCE_METRICS else 'lower = less agreement across datasets')
        rows[k] = r
    v = VERIFIED[model]
    assert abs(rows['iou_0.5']['mean_diff'] - v['paired_iou_0.5']['mean_cross_minus_within']) < 1e-9
    assert abs(rows['centroid']['mean_diff'] - v['paired_centroid']['mean_cross_minus_within']) < 1e-9
    # pairing sensitivity of the new metrics over seeds 0-99
    sens = []
    for seed in range(100):
        a2, b2, t2 = triplets(df, seed)
        ok2 = valid[a2] & valid[b2] & valid[t2]
        a2, b2, t2 = a2[ok2], b2[ok2], t2[ok2]
        w2 = spatial_metrics(native, pooled, a2, b2)
        x2 = spatial_metrics(native, pooled, a2, t2)
        sens.append({'seed': seed, **{k: float(np.nanmean(x2[k] - w2[k])) for k in w2}})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / f'pairing_sensitivity_altmetrics_{model}.csv', index=False)
    sens_summary = {k: {'median': float(sens[k].median()), 'range': [float(sens[k].min()), float(sens[k].max())],
                        'share_negative': float((sens[k] < 0).mean())} for k in sens if k != 'seed'}
    # map concentration (normalized entropy, native grid) by subset
    ent = map_entropy(native)
    conc = {}
    for split, lab, name in [('val', 1, 'val_fake'), ('test', 1, 'test_fake'), ('test', 0, 'test_real'), ('ood', 1, 'target_SD'), ('ood', 0, 'target_FFHQ')]:
        e = ent[((df.split == split) & (df.label == lab)).to_numpy() & valid]
        bi = [rng.integers(0, len(e), len(e)) for _ in range(N_BOOT)]
        conc[name] = {'n': int(len(e)), 'mean_norm_entropy': float(e.mean()), 'ci': q95([e[i].mean() for i in bi])}
    return rows, sens_summary, conc


# --------------------------------------------------- 4. incremental predictive value
def cv_oof(X, y, seed, n_rep=20):
    """Repeated stratified 5-fold out-of-fold probabilities, averaged over repeats."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=seed)
    acc = np.zeros(len(y))
    cnt = np.zeros(len(y))
    for tr, te in rskf.split(X, y):
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X[tr], y[tr])
        acc[te] += m.predict_proba(X[te])[:, 1]
        cnt[te] += 1
    return acc / cnt


def lr_test(X0, X1, y):
    f0 = sm.Logit(y, sm.add_constant(X0)).fit(disp=0)
    f1 = sm.Logit(y, sm.add_constant(X1)).fit(disp=0)
    stat = 2 * (f1.llf - f0.llf)
    df_ = X1.shape[1] - X0.shape[1]
    return {'lr_stat': float(stat), 'df': int(df_), 'p': float(chi2.sf(stat, df_))}


def compare_models(X0, X1, y, rng, seed):
    o0, o1 = cv_oof(X0, y, seed), cv_oof(X1, y, seed)
    gains = []
    for _ in range(N_BOOT):
        i = strat_boot_idx(y, rng)
        gains.append(roc_auc_score(y[i], o1[i]) - roc_auc_score(y[i], o0[i]))
    r = {'n': int(len(y)), 'n_errors': int(y.sum()),
         'cv_auroc_base': float(roc_auc_score(y, o0)), 'cv_auroc_plus_drift': float(roc_auc_score(y, o1)),
         'cv_auroc_gain': float(roc_auc_score(y, o1) - roc_auc_score(y, o0)), 'gain_ci': q95(gains)}
    try:
        r['likelihood_ratio'] = lr_test(X0, X1, y)
    except Exception as exc:  # perfect separation etc.
        r['likelihood_ratio'] = {'error': str(exc)}
    return r


def zs(v):
    return (v - v.mean()) / v.std()


def incremental(model, df):
    rng = np.random.default_rng(404)
    d = df[(df.split == 'ood') & df.valid_cam].reset_index(drop=True)
    err = (1 - d.correct).to_numpy().astype(int)
    unc = zs(-np.abs(d.prob_fake.to_numpy() - 0.5))
    dr = zs(d.drift.to_numpy())
    yhat = d.prediction.to_numpy().astype(float)
    out = {}
    # (a) deployment view: the predicted label is known, the true label is not
    if len(np.unique(yhat)) == 2:
        X0 = np.column_stack([unc, yhat, unc * yhat])
        X1 = np.column_stack([unc, yhat, unc * yhat, dr, dr * yhat])
    else:
        X0 = unc[:, None]
        X1 = np.column_stack([unc, dr])
    out['deployment_pooled'] = compare_models(X0, X1, err, rng, 11)
    # (b) oracle view: conditioning on the true class (not available in deployment)
    for lab in [0, 1]:
        m = d.label.to_numpy() == lab
        if len(np.unique(err[m])) < 2:
            out[f'oracle_label{lab}'] = None
            continue
        out[f'oracle_label{lab}'] = compare_models(unc[m][:, None], np.column_stack([unc[m], dr[m]]), err[m], rng, 12 + lab)
    return out


# --------------------------------------------- 1b. source-vs-target (OOD) detection
def ood_detection(model, df):
    rng = np.random.default_rng(505)
    d = df[df.split.isin(['test', 'ood'])].reset_index(drop=True)
    is_t = (d.split == 'ood').to_numpy().astype(int)
    msp = np.maximum(d.prob_fake, 1 - d.prob_fake).to_numpy()
    out = {}
    # score direction fixed in advance: low MSP = out-of-distribution; high drift = out-of-distribution
    out['msp_auroc'] = float(roc_auc_score(is_t, -msp))
    v = d.valid_cam.to_numpy()
    out['drift_auroc'] = float(roc_auc_score(is_t[v], d.drift.to_numpy()[v]))
    out['n_source'] = int((is_t == 0).sum())
    out['n_target'] = int(is_t.sum())
    out['n_valid_maps'] = int(v.sum())
    yv, mv, dv = is_t[v], -msp[v], d.drift.to_numpy()[v]
    bm, bd, bdiff = [], [], []
    for _ in range(N_BOOT):
        i = strat_boot_idx(yv, rng)
        a1, a2 = roc_auc_score(yv[i], mv[i]), roc_auc_score(yv[i], dv[i])
        bm.append(a1)
        bd.append(a2)
        bdiff.append(a2 - a1)
    out['msp_auroc_valid_subset'] = float(roc_auc_score(yv, mv))
    out['msp_auroc_ci'] = q95(bm)
    out['drift_auroc_ci'] = q95(bd)
    out['drift_minus_msp'] = {'estimate': out['drift_auroc'] - out['msp_auroc_valid_subset'], 'ci': q95(bdiff)}
    X0 = zs(mv)[:, None]
    X1 = np.column_stack([zs(mv), zs(dv)])
    o0, o1 = cv_oof(X0, yv, 21), cv_oof(X1, yv, 21)
    out['cv_auroc_msp'] = float(roc_auc_score(yv, o0))
    out['cv_auroc_msp_plus_drift'] = float(roc_auc_score(yv, o1))
    return out


# ------------------------------------------------------------------ 5. power / MDE
def power(spatial_rows):
    """Minimum detectable standardized effect (80% power, paired t approximation) and the
    number of triplets needed to detect the observed effect at the strictest Holm step."""
    tp = TTestPower()
    out = {}
    for k, r in spatial_rows.items():
        n = r['n']
        res = {'n': n, 'observed_dz': r['cohen_dz']}
        for name, alpha in [('alpha_0.05', 0.05), ('alpha_holm_step1_of_8', 0.05 / 8), ('alpha_holm_step1_of_18', 0.05 / 18)]:
            dz = tp.solve_power(nobs=n, alpha=alpha, power=0.8, alternative='two-sided')
            res[f'mde_dz_{name}'] = float(dz)
            res[f'mde_raw_{name}'] = float(dz * r['sd_diff'])
            if abs(r['cohen_dz']) > 0.02:
                res[f'n_needed_observed_dz_{name}'] = float(tp.solve_power(effect_size=abs(r['cohen_dz']), alpha=alpha, power=0.8, alternative='two-sided'))
        out[k] = res
    return out


def main():
    results = {'note': 'Post hoc. Image- or triplet-level bootstrap conditional on the fixed checkpoints.'}
    rel_rows = []
    spatial_all = {}
    for model in MODELS:
        df, native = load(model)
        r = {}
        r['calibration'], rel = calibration(model, df)
        rel_rows += rel
        r['auc_effects'] = auc_effects(model, df)
        r['ood_detection'] = ood_detection(model, df)
        r['incremental_error_prediction'] = incremental(model, df)
        rows, sens, conc = spatial(model, df, native)
        r['spatial_alt_metrics_seed0'] = rows
        r['spatial_alt_metrics_pairing_sensitivity'] = sens
        r['map_concentration'] = conc
        spatial_all[model] = rows
        results[model] = r
    # Holm: (i) the 10 new metric tests, (ii) the full 18-test family (8 original + 10 new)
    new = ['spearman_map', 'topk_iou_5', 'topk_iou_10', 'topk_iou_20', 'emd_7x7']
    old = ['iou_0.3', 'iou_0.5', 'iou_0.7', 'centroid']
    old_key = {'iou_0.3': 'paired_iou_0.3', 'iou_0.5': 'paired_iou_0.5', 'iou_0.7': 'paired_iou_0.7', 'centroid': 'paired_centroid'}
    keys_new = [(m, k) for m in MODELS for k in new]
    keys_all = keys_new + [(m, k) for m in MODELS for k in old]
    p_new = [spatial_all[m][k]['p_signflip'] for m, k in keys_new]
    # original p-values are taken from verified_statistics.json so the 18-test family uses the published values
    p_all = p_new + [VERIFIED[m][old_key[k]]['sign_permutation_p'] for m, k in keys_all[len(keys_new):]]
    for (m, k), ph in zip(keys_new, holm(p_new)):
        results[m]['spatial_alt_metrics_seed0'][k]['holm_p_new10'] = ph
    for (m, k), ph in zip(keys_all, holm(p_all)):
        results[m]['spatial_alt_metrics_seed0'][k]['holm_p_all18'] = ph
        if k in old:
            results[m]['spatial_alt_metrics_seed0'][k]['p_signflip_published'] = VERIFIED[m][old_key[k]]['sign_permutation_p']
    for m in MODELS:
        results[m]['power'] = power(results[m]['spatial_alt_metrics_seed0'])
    pd.DataFrame(rel_rows).to_csv(OUT / 'reliability_bins.csv', index=False)
    flat = []
    for m in MODELS:
        for k, r in results[m]['spatial_alt_metrics_seed0'].items():
            flat.append({'model': m, 'metric': k, **{x: (json.dumps(y) if isinstance(y, list) else y) for x, y in r.items()}})
    pd.DataFrame(flat).to_csv(OUT / 'spatial_alt_metrics_seed0.csv', index=False)
    (OUT / 'extra_analyses.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
