"""Experiments C and D (post hoc): repeat the paper's spatial analyses with other attribution
methods (Grad-CAM++, Score-CAM, LayerCAM, Integrated Gradients) and with Grad-CAM/LayerCAM at
earlier EfficientNet-B0 blocks.

Inputs: per-image maps from extract_methods.py (local work directory) and the archived
predictions in revision/runs/. For each map type the script recomputes, with the paper's code
(analysis/extra_analyses.py, revision/analyze_verified.py definitions):
  * the 18 seed-0 shared-anchor tests (9 agreement measures x 2 checkpoints), Holm within the 18;
  * centroid drift from the fake-labeled validation reference and its Spearman correlation with
    target errors, pooled and by true label, at 0.5 and at the validation-selected threshold;
  * per-image rank agreement with the paper's Grad-CAM map.
Grad-CAM itself is run through the same code and must reproduce the published values.
Output: analysis/results/images/exp_cd_methods.json and exp_cd_methods_summary.csv (aggregates only).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))  # own helpers (python -I drops the script dir)
import extra_analyses as X

REPO = HERE.parents[1]
RES = REPO / 'analysis/results/images'
METHODS = {'CustomCNN': ['gradcam', 'gradcampp', 'layercam', 'scorecam', 'ig'],
           'EfficientNetB0': ['gradcam', 'gradcampp', 'layercam', 'scorecam', 'ig',
                              'gradcam_block5c_add', 'layercam_block5c_add', 'gradcam_block3b_add', 'layercam_block3b_add']}
FAMILIES = {'gradcam': 'gradcam', 'gradcampp': 'gradcampp', 'layercam': 'layercam', 'scorecam': 'scorecam', 'ig': 'ig',
            'block5c_add': ('gradcam_block5c_add', 'gradcam'), 'block3b_add': ('gradcam_block3b_add', 'gradcam')}
MEASURES = ['iou_0.3', 'iou_0.5', 'iou_0.7', 'centroid', 'spearman_map', 'topk_iou_5', 'topk_iou_10', 'topk_iou_20', 'emd_7x7']
THR = json.loads((REPO / 'analysis/threshold_sensitivity.json').read_text())


def load_maps(work, model, method, n):
    z = np.load(work / 'methods' / model / f'{method}.npz')
    h = np.full((n,) + z['heatmaps'].shape[1:], np.nan, np.float64)
    h[z['index']] = z['heatmaps']
    have = np.zeros(n, bool); have[z['index']] = True
    return h, have


def spatial18(df, native, have, rng):
    valid = have & (np.nan_to_num(native).reshape(len(native), -1).max(1) > 0)
    nat = np.nan_to_num(native)
    pooled = X.pool7(nat)
    h56 = X.resized56(nat)
    c56 = X.centroid(h56)
    a, b, t = X.triplets(df, 0)
    ok = valid[a] & valid[b] & valid[t]
    a, b, t = a[ok], b[ok], t[ok]
    w = X.spatial_metrics(nat, pooled, a, b); x = X.spatial_metrics(nat, pooled, a, t)
    for tau in [.3, .5, .7]:
        m = h56 >= tau
        w[f'iou_{tau}'] = (m[a] & m[b]).sum((1, 2)) / np.maximum((m[a] | m[b]).sum((1, 2)), 1)
        x[f'iou_{tau}'] = (m[a] & m[t]).sum((1, 2)) / np.maximum((m[a] | m[t]).sum((1, 2)), 1)
    w['centroid'] = np.linalg.norm(c56[a] - c56[b], axis=1) / np.sqrt(2)
    x['centroid'] = np.linalg.norm(c56[a] - c56[t], axis=1) / np.sqrt(2)
    rows = {}
    for k in MEASURES:
        r = X.paired_stats(x[k] - w[k], rng)
        sgn = -1 if k in X.DISTANCE_METRICS else 1  # negative = less agreement across datasets
        r.update(within=float(np.nanmean(w[k])), cross=float(np.nanmean(x[k])), dz_agreement=sgn * r['cohen_dz'])
        rows[k] = r
    return rows, valid, h56, c56


def drift_error(df, valid, h56, c56, model, rng, youden=None):
    ref = h56[(df.split == 'val').to_numpy() & (df.label == 1).to_numpy() & valid].mean(0)
    refc = X.centroid(ref[None])[0]
    drift = np.linalg.norm(c56 - refc, axis=1) / np.sqrt(2)
    out = {}
    for thr_name, thr in [('0.5', 0.5), ('val_youden', THR[model]['threshold_val_youden'] if youden is None else youden)]:
        err = ((df.prob_fake.to_numpy() >= thr).astype(int) != df.label.to_numpy()).astype(int)
        res = {}
        for lab in ['all', 0, 1]:
            keep = (df.split == 'ood').to_numpy() & valid
            if lab != 'all':
                keep &= df.label.to_numpy() == lab
            e, d = err[keep], drift[keep]
            if len(np.unique(e)) < 2:
                res[str(lab)] = {'n': int(keep.sum()), 'rho': None}
                continue
            boots = []
            for _ in range(2000):
                i = rng.integers(0, len(e), len(e))
                r = spearmanr(d[i], e[i]).statistic
                if np.isfinite(r):
                    boots.append(r)
            res[str(lab)] = {'n': int(keep.sum()), 'rho': float(spearmanr(d, e).statistic), 'ci': X.q95(boots)}
        out[thr_name] = res
    return out, drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    out = {'note': 'Post hoc. Seed-0 triplets; image/triplet bootstrap conditional on the fixed checkpoints.'}
    flat = []
    for model in X.MODELS:
        df = pd.read_csv(X.RUNS / model / 'analysis_per_image.csv')
        n = len(df)
        g_ref, _ = load_maps(work, model, 'gradcam', n)
        arch = np.load(X.RUNS / model / 'cams.npz')['heatmaps']
        assert np.abs(g_ref - arch).max() < 1e-3
        out[model] = {}
        for method in METHODS[model]:
            p = work / 'methods' / model / f'{method}.npz'
            if not p.exists():
                print('missing', model, method); continue
            native, have = load_maps(work, model, method, n)
            rng = np.random.default_rng(606)
            rows, valid, h56, c56 = spatial18(df, native, have, rng)
            de, drift = drift_error(df, valid, h56, c56, model, rng)
            # agreement with the paper's Grad-CAM (common 56x56 grid; nonempty in both)
            g56 = X.resized56(np.nan_to_num(g_ref))
            both = valid & (g_ref.reshape(n, -1).max(1) > 0)
            agree = np.array([spearmanr(u.ravel(), v.ravel()).statistic for u, v in zip(h56[both], g56[both])])
            r = {'native_shape': list(native.shape[1:]), 'n_maps': int(have.sum()), 'empty_maps': int((have & ~valid).sum()),
                 'triplets_complete': rows['iou_0.5']['n'], 'spatial18': rows, 'drift_error': de,
                 'rank_agreement_with_gradcam': {'n': int(both.sum()), 'median': float(np.median(agree)),
                                                 'q25': float(np.quantile(agree, .25)), 'q75': float(np.quantile(agree, .75))},
                 'mean_entropy': float(np.nanmean(X.map_entropy(np.nan_to_num(native))[valid]))}
            if method == 'gradcam':
                ver = X.VERIFIED[model]
                assert abs(rows['iou_0.5']['mean_diff'] - ver['paired_iou_0.5']['mean_cross_minus_within']) < 1e-6
                assert abs(rows['centroid']['mean_diff'] - ver['paired_centroid']['mean_cross_minus_within']) < 1e-6
                assert abs(de['0.5']['all']['rho'] - ver['drift_error']['all']['rho']) < 1e-6
                r['reproduces_published'] = True
            out[model][method] = r
            print(model, method, 'done', flush=True)
    # Holm within each method family: 18 tests (9 measures x 2 models); layer families: EfficientNet-B0
    # early-layer map + CustomCNN paper-layer Grad-CAM (CustomCNN has no earlier-layer variant), 18 tests.
    allp = []
    for fam in ['gradcam', 'gradcampp', 'layercam', 'scorecam', 'ig', 'gradcam_block5c_add', 'layercam_block5c_add', 'gradcam_block3b_add', 'layercam_block3b_add']:
        keys = []
        for model in X.MODELS:
            meth = fam if fam in out[model] else ('gradcam' if fam.startswith('gradcam_') else 'layercam' if fam.startswith('layercam_') else None)
            if meth is None or meth not in out[model]:
                continue
            keys += [(model, meth, k) for k in MEASURES]
        if not keys:
            continue
        ps = [out[m][me]['spatial18'][k]['p_signflip'] for m, me, k in keys]
        for (m, me, k), ph in zip(keys, X.holm(ps)):
            if me == fam or (m == 'EfficientNetB0'):
                out[m][me]['spatial18'][k]['holm_p_18'] = ph
        if fam in ('gradcampp', 'layercam', 'scorecam', 'ig'):
            allp += [(m, me, k, p) for (m, me, k), p in zip(keys, ps)]
    # stricter view: Holm across all 4 alternative methods x 18 tests = 72
    for (m, me, k, _), ph in zip(allp, X.holm([x[3] for x in allp])):
        out[m][me]['spatial18'][k]['holm_p_72_alt_methods'] = ph
    for model in X.MODELS:
        for method, r in out[model].items():
            for k, s in r['spatial18'].items():
                flat.append({'model': model, 'method': method, 'measure': k, 'n': s['n'], 'within': s['within'], 'cross': s['cross'],
                             'diff': s['mean_diff'], 'ci_lo': s['ci'][0], 'ci_hi': s['ci'][1], 'dz_agreement': s['dz_agreement'],
                             'p': s['p_signflip'], 'holm_p_18': s.get('holm_p_18'), 'holm_p_72': s.get('holm_p_72_alt_methods')})
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'exp_cd_methods.json').write_text(json.dumps(out, indent=2, allow_nan=False))
    pd.DataFrame(flat).to_csv(RES / 'exp_cd_methods_summary.csv', index=False)
    for model in X.MODELS:
        for method, r in out[model].items():
            s = r['spatial18']; d = r['drift_error']
            print(f"{model:15s} {method:22s} agree={r['rank_agreement_with_gradcam']['median']:+.2f} empty={r['empty_maps']:3d} "
                  f"rho_map dz={s['spearman_map']['dz_agreement']:+.2f} pH={s['spearman_map'].get('holm_p_18', float('nan')):.3f} "
                  f"emd dz={s['emd_7x7']['dz_agreement']:+.2f} pH={s['emd_7x7'].get('holm_p_18', float('nan')):.3f} "
                  f"iou.5 dz={s['iou_0.5']['dz_agreement']:+.2f} | drift rho all/FFHQ/SD@0.5: "
                  + '/'.join('NA' if d['0.5'][k]['rho'] is None else f"{d['0.5'][k]['rho']:+.3f}" for k in ['all', '0', '1'])
                  + ' @youden: ' + '/'.join('NA' if d['val_youden'][k]['rho'] is None else f"{d['val_youden'][k]['rho']:+.3f}" for k in ['all', '0', '1']))


if __name__ == '__main__':
    main()
