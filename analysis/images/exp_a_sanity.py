"""Experiment A (post hoc): model-parameter randomization tests (Adebayo et al. 2018) for the
paper's Grad-CAM maps.

Fixed subset (seed 2026): 100 source-test real, 100 source-test manipulated, 100 FFHQ-labeled and
100 SD-labeled target images. Layers are grouped into blocks and re-initialized
(a) cumulatively from the output layer downwards (cascading) and (b) one block at a time
(independent). Re-initialization draws every kernel from the layer's own initializer
(fixed seed), sets biases and BN shifts to 0, BN scales and moving variances to 1 and moving
means to 0; the input rescaling/normalization layers are never changed. Three random draws.

Grad-CAM is always taken at the paper's layer (conv_final / top_conv) for the sigmoid fake
probability. Similarity between the original and randomized map: Spearman rank correlation on
the native grid and SSIM on the common 56x56 grid. Reference levels: the same similarity
between original maps of two different images from the subset (random pairs, seed 1).

Output: analysis/results/images/exp_a_sanity.json (aggregates only).
"""
import argparse, json, re, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))  # own helpers (python -I drops the script dir)
import camlib as C

GROUPS = {
    'CustomCNN': [('logit', ['logit']), ('dense_head', ['head_dense', 'bn_head']), ('conv_final', ['conv_final', 'bn_final']),
                  ('conv2', ['conv2', 'bn2']), ('conv1', ['conv1', 'bn1'])],
    'EfficientNetB0': [('dense_out', ['dense_2']), ('top_conv', ['top_conv', 'top_bn'])] +
                      [(f'block{b}', f'^block{b}[a-z]_') for b in range(7, 0, -1)] + [('stem', ['stem_conv', 'stem_bn'])],
}


def subset(df):
    rng = np.random.default_rng(2026)
    parts = []
    for split, lab in [('test', 0), ('test', 1), ('ood', 0), ('ood', 1)]:
        parts.append(np.sort(rng.choice(np.flatnonzero((df.split == split) & (df.label == lab)), 100, replace=False)))
    return np.concatenate(parts)


def all_layers(model):
    out = []
    for l in model.layers:
        if isinstance(l, tf.keras.Model):
            out += l.layers
        else:
            out.append(l)
    return out


def resolve(model, spec):
    layers = all_layers(model)
    if isinstance(spec, str):
        return [l for l in layers if re.match(spec, l.name) and l.weights]
    return [l for l in layers if l.name in spec]


def reinit(layer, seed):
    for k, v in enumerate(layer.weights):
        n = v.name.split('/')[-1]
        shape, dtype = v.shape, v.dtype
        if n in ('kernel', 'depthwise_kernel'):
            init = getattr(layer, 'depthwise_initializer', None) or getattr(layer, 'kernel_initializer')
            cfg = tf.keras.initializers.serialize(init)
            cfg = cfg.get('config', {}) if isinstance(cfg, dict) else {}
            cls = type(init)
            cfg = dict(cfg); cfg['seed'] = seed + k
            try:
                new = cls(**cfg)(shape, dtype=dtype)
            except TypeError:
                new = tf.keras.initializers.GlorotUniform(seed=seed + k)(shape, dtype=dtype)
        elif n in ('gamma', 'moving_variance'):
            new = tf.ones(shape, dtype)
        elif n in ('bias', 'beta', 'moving_mean'):
            new = tf.zeros(shape, dtype)
        else:
            raise ValueError(f'unhandled weight {v.name} in {layer.name}')
        v.assign(new)


def cams(model, name, xs):
    ex = C.Explainer(model, [C.PAPER_LAYER[name]])
    fn = C.make_gradient_fn(ex)
    P, H = [], []
    for x in xs:
        p, a, g = fn(x)
        P.append(p.numpy()); H.append(C.gradcam(a[0], g[0]).numpy())
    return np.concatenate(P), np.concatenate(H)


def sims(h0, h1):
    r56a, r56b = C.resize_maps(h0, 56), C.resize_maps(h1, 56)
    sp, ss = [], []
    for u, v, a, b in zip(h0, h1, r56a, r56b):
        sp.append(spearmanr(u.ravel(), v.ravel()).statistic if u.std() > 0 and v.std() > 0 else np.nan)
        ss.append(structural_similarity(a, b, data_range=1.0) if a.max() > 0 or b.max() > 0 else np.nan)
    return np.array(sp), np.array(ss)


def summ(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return {'n': 0}
    return {'n': int(len(v)), 'median': float(np.median(v)), 'q25': float(np.quantile(v, .25)), 'q75': float(np.quantile(v, .75)), 'mean': float(v.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--draws', type=int, default=3)
    a = ap.parse_args()
    df = C.image_table(a.source_root, Path(a.work) / 'ood')
    idx = subset(df)
    groups = {'source_real': slice(0, 100), 'source_fake': slice(100, 200), 'target_FFHQ': slice(200, 300), 'target_SD': slice(300, 400)}
    out = {'subset': {'n': len(idx), 'seed': 2026, 'composition': '100 per source-test class and target class'}, 'draws': a.draws}
    for name in C.MODELS:
        t0 = time.time()
        xs = [C.load_tensor(df.resolved.iloc[idx[i:i + 20]], name) for i in range(0, len(idx), 20)]
        model = C.load_model(name)
        p0, h0 = cams(model, name, xs)
        ref = np.load(Path(a.work) / 'repro' / name / 'gradcam.npz')['heatmaps'][idx]
        assert np.abs(h0 - ref).max() < 1e-4
        rp = np.random.default_rng(1).permutation(len(idx))
        bsp, bss = sims(h0, h0[rp])
        res = {'original_empty': int((h0.reshape(len(h0), -1).max(1) == 0).sum()),
               'between_image_reference': {'spearman': summ(bsp), 'ssim': summ(bss)}, 'cascading': [], 'independent': []}
        names = GROUPS[name]
        for mode in ['cascading', 'independent']:
            for j, (gname, spec) in enumerate(names):
                acc = {'spearman': [], 'ssim': [], 'empty': [], 'dprob': []}
                for d in range(a.draws):
                    m = C.load_model(name)
                    todo = names[:j + 1] if mode == 'cascading' else [names[j]]
                    nl = 0
                    for gi, (_, sp) in enumerate(todo):
                        for li, layer in enumerate(resolve(m, sp)):
                            reinit(layer, seed=1000 * d + 100 * gi + li * 7 + 17)
                            nl += 1
                    p1, h1 = cams(m, name, xs)
                    s1, s2 = sims(h0, h1)
                    acc['spearman'].append(s1); acc['ssim'].append(s2)
                    acc['empty'].append(float((h1.reshape(len(h1), -1).max(1) == 0).mean()))
                    acc['dprob'].append(float(np.median(np.abs(p1 - p0))))
                sp, ss = np.nanmean(np.stack(acc['spearman']), 0), np.nanmean(np.stack(acc['ssim']), 0)
                row = {'block': gname, 'layers_reinitialized': nl, 'spearman': summ(sp), 'ssim': summ(ss),
                       'share_empty_randomized': float(np.mean(acc['empty'])), 'median_abs_dprob': float(np.mean(acc['dprob'])),
                       'by_subset': {k: {'spearman_median': summ(sp[s]).get('median'), 'ssim_median': summ(ss[s]).get('median')} for k, s in groups.items()}}
                res[mode].append(row)
                print(name, mode, gname, nl, json.dumps({k: row[k] for k in ['spearman', 'ssim', 'share_empty_randomized', 'median_abs_dprob']}), flush=True)
        res['seconds'] = time.time() - t0
        out[name] = res
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'exp_a_sanity.json').write_text(json.dumps(out, indent=2))
    print('DONE')


if __name__ == '__main__':
    main()
