"""Experiments C and D: alternative attribution maps for the same 2,144 images and the same
input tensors as the archived Grad-CAM run.

Gradient methods (one pass, all images): Grad-CAM, Grad-CAM++, LayerCAM at the paper's layer;
Grad-CAM and LayerCAM at earlier EfficientNet-B0 blocks (block5c_add 14x14, block3b_add 28x28);
Integrated Gradients (black baseline, 32-step right Riemann sum), reduced to a spatial map as the
positive part of the channel sum, average-pooled to 56x56.
Score-CAM (--scorecam): weights alpha_k = p(x * H_k) - p(0), where H_k is channel k upsampled
bilinearly to 224x224 and min-max scaled (Wang et al. 2020, increase of confidence, no softmax).
Score-CAM needs one forward pass per channel, so it runs on a fixed 688-image subset (see subset_scorecam()).

Outputs (local, per image) go to WORK/methods/<model>/<method>.npz.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))  # own helpers (python -I drops the script dir)
import camlib as C

EARLY = {'EfficientNetB0': ['block5c_add', 'block3b_add'], 'CustomCNN': []}


def subset_scorecam(df, model):
    """Images the spatial and drift analyses need (same subset for both checkpoints): all 144
    fake-labeled validation images (drift reference), all 144 manipulated source-test images
    (triplet anchors and within-source partners), and 400 target images: the 72 seed-0 triplet
    partners plus random SD-labeled images up to 200 and 200 random FFHQ-labeled images (seed 7)."""
    val_fake = np.flatnonzero((df.split == 'val') & (df.label == 1))
    test = np.flatnonzero((df.split == 'test') & (df.label == 1))
    idx = np.flatnonzero((df.split == 'test') & (df.label == 1))
    target = np.flatnonzero((df.split == 'ood') & (df.label == 1))
    rng = np.random.default_rng(0); rng.permutation(idx); t0 = rng.choice(target, 72, replace=False)  # seed-0 triplet partners
    r = np.random.default_rng(7)
    rest = np.setdiff1d(target, t0)
    sd = np.concatenate([t0, r.choice(rest, 200 - 72, replace=False)])
    ffhq = r.choice(np.flatnonzero((df.split == 'ood') & (df.label == 0)), 200, replace=False)
    return np.sort(np.concatenate([val_fake, test, sd, ffhq]))


def ig_fn(model):
    @tf.function(reduce_retracing=True)
    def fn(x, steps=32):
        total = tf.zeros_like(x)
        for s in tf.range(1, steps + 1):
            xs = x * tf.cast(s, x.dtype) / steps
            with tf.GradientTape() as tape:
                tape.watch(xs)
                p = model(xs, training=False)[:, 0]
            total += tape.gradient(p, xs)
        return x * total / steps
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--model', choices=C.MODELS, required=True)
    ap.add_argument('--scorecam', action='store_true')
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    work = Path(a.work)
    df = C.image_table(a.source_root, work / 'ood')
    model = C.load_model(a.model)
    od = work / 'methods' / a.model
    od.mkdir(parents=True, exist_ok=True)
    ref = np.load(work / 'repro' / a.model / 'gradcam.npz')
    if not a.scorecam:
        layers = [C.PAPER_LAYER[a.model]] + EARLY[a.model]
        ex = C.Explainer(model, layers)
        fn = C.make_gradient_fn(ex)
        ig = ig_fn(model)
        res = {k: [] for k in ['gradcam', 'gradcampp', 'layercam', 'ig'] + [f'gradcam_{l}' for l in EARLY[a.model]] + [f'layercam_{l}' for l in EARLY[a.model]]}
        t0 = time.time()
        for i in range(0, len(df), a.batch):
            x = C.load_tensor(df.resolved.iloc[i:i + a.batch], a.model)
            p, acts, grads = fn(x)
            res['gradcam'].append(C.gradcam(acts[0], grads[0]).numpy())
            res['gradcampp'].append(C.gradcampp(acts[0], grads[0]).numpy())
            res['layercam'].append(C.layercam(acts[0], grads[0]).numpy())
            for j, l in enumerate(EARLY[a.model]):
                res[f'gradcam_{l}'].append(C.gradcam(acts[j + 1], grads[j + 1]).numpy())
                res[f'layercam_{l}'].append(C.layercam(acts[j + 1], grads[j + 1]).numpy())
            att = tf.nn.relu(tf.reduce_sum(ig(x), axis=-1))[..., None]
            att = tf.nn.avg_pool2d(att, 4, 4, 'VALID')[..., 0]
            res['ig'].append(C.normalize(att).numpy())
            if i % 320 == 0:
                print(a.model, i, f'{time.time() - t0:.0f}s', flush=True)
        for k, v in res.items():
            np.savez_compressed(od / f'{k}.npz', heatmaps=np.concatenate(v).astype(np.float32), index=np.arange(len(df)))
        g = np.concatenate(res['gradcam'])
        check = {'gradcam_vs_repro_max_abs_diff': float(np.abs(g - ref['heatmaps']).max())}
        print(check)
        assert check['gradcam_vs_repro_max_abs_diff'] < 1e-4
    else:
        idx = subset_scorecam(df, a.model)
        ex = C.Explainer(model, [C.PAPER_LAYER[a.model]])

        @tf.function(reduce_retracing=True)
        def feats(x):
            acts, p = ex.forward(x)
            return acts[0], p

        @tf.function(reduce_retracing=True)
        def prob(x):
            return model(x, training=False)[:, 0]
        base = float(prob(tf.zeros((1, 224, 224, 3)))[0])
        maps = []
        t0 = time.time()
        for n, i in enumerate(idx):
            x = C.load_tensor([df.resolved.iloc[i]], a.model)
            A, _ = feats(x)
            A = A[0]  # h, w, K
            up = tf.image.resize(A[None], (224, 224), method='bilinear')[0]
            lo = tf.reduce_min(up, axis=(0, 1)); hi = tf.reduce_max(up, axis=(0, 1))
            H = tf.math.divide_no_nan(up - lo, hi - lo)  # 224, 224, K
            K = H.shape[-1]
            scores = []
            for k0 in range(0, K, 128):
                m = tf.transpose(H[..., k0:k0 + 128], (2, 0, 1))[..., None]
                scores.append(prob(x * m).numpy())
            w = np.concatenate(scores) - base
            cam = tf.nn.relu(tf.reduce_sum(A * w.astype(np.float32), axis=-1))
            maps.append(tf.math.divide_no_nan(cam, tf.reduce_max(cam)).numpy())
            if n % 50 == 0:
                print(a.model, 'scorecam', n, len(idx), f'{time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(od / 'scorecam.npz', heatmaps=np.stack(maps).astype(np.float32), index=idx, baseline_prob=base)
    print('DONE', a.model, 'scorecam' if a.scorecam else 'gradient methods', flush=True)


if __name__ == '__main__':
    main()
