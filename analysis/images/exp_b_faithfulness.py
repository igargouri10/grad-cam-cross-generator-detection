"""Experiment B (post hoc): are the paper's Grad-CAM maps faithful to the score they explain
(the sigmoid fake probability)?

Same fixed 400-image subset as Experiment A (100 per source-test class and target class).
Maps compared: Grad-CAM at the paper's layer; a random map (i.i.d. uniform on the map's native
grid, seed per image); a fixed centred Gaussian map (SD = 1/4 of the width) on the native grid.
All maps are bilinearly upsampled to 224x224 and pixels ranked by value (ties broken at random).

Deletion (Petsiuk et al. 2018): the top-ranked pixels are set to 0 in 5% steps (21 points).
Insertion: starting from a Gaussian-blurred copy (sigma = 5 px), top-ranked original pixels are
restored in 5% steps. Score = mean fake probability over the curve (normalized AUC).
ROAD (Rong et al. 2022): MoRF and LeRF removal of 10/30/50/70/90% of pixels with noisy linear
imputation (road.py); score = mean fake probability over the five fractions.

Signed so that a positive "gain" means Grad-CAM is more faithful than the baseline:
deletion: baseline - Grad-CAM; insertion: Grad-CAM - baseline; MoRF: baseline - Grad-CAM;
LeRF: Grad-CAM - baseline. Paired by image; 10,000 bootstrap resamples, 20,000 sign flips;
Holm across the 32 Grad-CAM-vs-random tests (2 models x 4 subsets x 4 measures).
Output: analysis/results/images/exp_b_faithfulness.json (aggregates only).
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.ndimage import gaussian_filter
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))  # own helpers (python -I drops the script dir)
import camlib as C
import road
from exp_a_sanity import subset

STEPS = np.linspace(0, 1, 21)
FRACS = [0.1, 0.3, 0.5, 0.7, 0.9]
SUBSETS = {'source_real': slice(0, 100), 'source_fake': slice(100, 200), 'target_FFHQ': slice(200, 300), 'target_SD': slice(300, 400)}


def center_map(s):
    yy, xx = np.indices((s, s)) / (s - 1)
    return np.exp(-((xx - .5) ** 2 + (yy - .5) ** 2) / (2 * .25 ** 2)).astype(np.float32)


def order_of(m224, rng):
    v = m224.ravel().astype(np.float64) + rng.uniform(0, 1e-9, m224.size)
    return np.argsort(-v, kind='stable')


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); prev = 0
    for i, j in enumerate(o):
        prev = max(prev, min(1, (len(p) - i) * p[j])); adj[j] = prev
    return adj


def paired(d, rng):
    d = d[np.isfinite(d)]; n = len(d)
    boot = d[rng.integers(0, n, (10000, n))].mean(1)
    null = (d * rng.choice([-1, 1], (20000, n))).mean(1)
    return {'n': n, 'mean_gain': float(d.mean()), 'ci': np.quantile(boot, [.025, .975]).tolist(),
            'dz': float(d.mean() / d.std(ddof=1)) if d.std() > 0 else None,
            'p_signflip': float((1 + (np.abs(null) >= abs(d.mean())).sum()) / 20001)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    work = Path(a.work)
    df = C.image_table(a.source_root, work / 'ood')
    idx = subset(df)
    out = {'subset_n': len(idx), 'steps': len(STEPS), 'road_fractions': FRACS}
    tests = []
    pool = ProcessPoolExecutor(a.workers)
    for name in C.MODELS:
        t0 = time.time()
        model = C.load_model(name)
        predict = tf.function(lambda x: model(x, training=False)[:, 0], reduce_retracing=True)
        scale = 1.0 if name == 'CustomCNN' else 255.0
        gc = np.load(work / 'repro' / name / 'gradcam.npz')['heatmaps'][idx]
        s = gc.shape[-1]
        empty = gc.reshape(len(gc), -1).max(1) == 0
        rng_maps = np.random.default_rng(31)
        maps = {'gradcam': gc, 'random': rng_maps.uniform(0, 1, gc.shape).astype(np.float32), 'center': np.repeat(center_map(s)[None], len(gc), 0)}
        per = {k: {m: np.zeros(len(idx)) for m in maps} for k in ['deletion', 'insertion', 'morf', 'lerf']}
        p_orig = np.zeros(len(idx))
        curves = {m: {'deletion': np.zeros((len(idx), len(STEPS))), 'insertion': np.zeros((len(idx), len(STEPS)))} for m in maps}

        def pred(batch):
            return np.concatenate([predict(tf.constant(batch[i:i + 64] * scale)).numpy() for i in range(0, len(batch), 64)])
        X01 = [C.load_tensor([df.resolved.iloc[i]], name).numpy()[0] / scale for i in idx]
        ORD = []
        for n in range(len(idx)):
            rng = np.random.default_rng(1000 + n)
            ORD.append({m: order_of(tf.image.resize(maps[m][n][None, ..., None], (224, 224), method='bilinear').numpy()[0, ..., 0], rng) for m in maps})
        jobs = [(X01[n].astype(np.float64), ORD[n][m], FRACS, 5000 + n) for n in range(len(idx)) for m in ['gradcam', 'random']]
        road_iter = pool.map(road.road_batch, jobs)
        for n, i in enumerate(idx):
            x01 = X01[n]
            blur = np.stack([gaussian_filter(x01[..., c], 5) for c in range(3)], -1)
            orders = ORD[n]
            batch = [x01]
            for m in maps:
                for f in STEPS:
                    k = int(round(f * 224 * 224)); mk = np.zeros(224 * 224, bool); mk[orders[m][:k]] = True; mk = mk.reshape(224, 224, 1)
                    batch.append(np.where(mk, 0.0, x01))
                for f in STEPS:
                    k = int(round(f * 224 * 224)); mk = np.zeros(224 * 224, bool); mk[orders[m][:k]] = True; mk = mk.reshape(224, 224, 1)
                    batch.append(np.where(mk, x01, blur))
            road_imgs = [next(road_iter), next(road_iter)]
            batch = np.concatenate([np.stack(batch).astype(np.float32)] + road_imgs)
            p = pred(batch)
            p_orig[n] = p[0]
            j = 1
            for m in maps:
                dl, ins = p[j:j + 21], p[j + 21:j + 42]; j += 42
                curves[m]['deletion'][n], curves[m]['insertion'][n] = dl, ins
                per['deletion'][m][n] = np.trapezoid(dl, STEPS); per['insertion'][m][n] = np.trapezoid(ins, STEPS)
            for m in ['gradcam', 'random']:
                r = p[j:j + 10]; j += 10
                per['morf'][m][n] = r[:5].mean(); per['lerf'][m][n] = r[5:].mean()
            for m in ['center']:
                per['morf'][m][n] = np.nan; per['lerf'][m][n] = np.nan
            if n % 50 == 0:
                print(name, n, f'{time.time() - t0:.0f}s', flush=True)
        res = {'empty_gradcam_in_subset': int(empty.sum()), 'mean_p_orig': {k: float(p_orig[s_].mean()) for k, s_ in SUBSETS.items()},
               'raw_scores': {}, 'gain_vs_random': {}, 'gain_vs_center': {}, 'mean_curves': {}}
        sign = {'deletion': -1, 'insertion': 1, 'morf': -1, 'lerf': 1}
        rng = np.random.default_rng(77)
        keep = ~empty
        for k, s_ in SUBSETS.items():
            sel = np.zeros(len(idx), bool); sel[s_] = True; sel &= keep
            res['raw_scores'][k] = {meas: {m: float(np.nanmean(per[meas][m][sel])) for m in maps} for meas in per}
            res['gain_vs_random'][k] = {}
            res['gain_vs_center'][k] = {}
            for meas in per:
                g = sign[meas] * (per[meas]['gradcam'][sel] - per[meas]['random'][sel])
                r = paired(g, rng); res['gain_vs_random'][k][meas] = r; tests.append((name, k, meas, r))
                if meas in ('deletion', 'insertion'):
                    res['gain_vs_center'][k][meas] = paired(sign[meas] * (per[meas]['gradcam'][sel] - per[meas]['center'][sel]), rng)
            res['mean_curves'][k] = {m: {c: curves[m][c][sel].mean(0).tolist() for c in ['deletion', 'insertion']} for m in maps}
        res['seconds'] = time.time() - t0
        out[name] = res
    for (name, k, meas, r), ph in zip(tests, holm([t[3]['p_signflip'] for t in tests])):
        r['holm_p_32'] = float(ph)
    pool.shutdown()
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'exp_b_faithfulness.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({n: out[n]['gain_vs_random'] for n in C.MODELS}, indent=1))


if __name__ == '__main__':
    main()
