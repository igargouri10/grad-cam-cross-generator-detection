"""Experiment F (post hoc): training-seed variance.

Retrains each architecture from scratch with the documented recipe on the same train/val split
and evaluates it exactly like the archived checkpoints:
  CustomCNN v3.1 (retrain_customcnn.py): Conv-BN-ReLU x3 + GAP + Dense(256)-BN-ReLU-Dropout(0.5),
    Adam 1e-4, batch 32, binary cross-entropy, augmentation (flip, rotation 0.1, translation 0.1,
    zoom 0.1) after batching, shuffle buffer 1024, up to 30 epochs, EarlyStopping(val_auc,
    patience 4, restore best), ModelCheckpoint(val_auc) = evaluated model.
  EfficientNet-B0 (paper_pipeline_v3.py): ImageNet weights, frozen base + GAP + Dropout(0.3) +
    Dense(1, sigmoid); phase 1 Adam 1e-4 up to 30 epochs; phase 2 whole base unfrozen, Adam 1e-5,
    up to 30 epochs; same callbacks (patience 5) shared across phases.
Known deviations: macOS arm64 CPU instead of Windows CPU; op determinism not enforced; decoded
images are cached in memory before shuffling (does not change the sampled batches' content).
Seeds are 1..N (the archived runs used 42 on another platform and are not re-created).

Per seed the script reports source-test and target ROC-AUC, balanced accuracy at 0.5, the
validation-Youden threshold, the seed-0 triplet effects for four agreement measures, and the
within-class drift-error correlations, using the same code as exp_cd_analysis.py.
Checkpoints and per-image outputs stay in the local work directory.
"""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))  # own helpers (python -I drops the script dir)
import camlib as C
import exp_cd_analysis as E


def build_custom_cnn():
    inputs = layers.Input(shape=(224, 224, 3), name='input')
    x = layers.Conv2D(32, (3, 3), padding='same', name='conv1')(inputs)
    x = layers.BatchNormalization(name='bn1')(x); x = layers.Activation('relu', name='act1')(x); x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), padding='same', name='conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x); x = layers.Activation('relu', name='act2')(x); x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), padding='same', name='conv_final')(x)
    x = layers.BatchNormalization(name='bn_final')(x); x = layers.Activation('relu', name='act_final')(x); x = layers.MaxPooling2D((2, 2))(x)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dense(256, name='head_dense')(x); x = layers.BatchNormalization(name='bn_head')(x)
    x = layers.Activation('relu', name='head_act')(x); x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation='sigmoid', name='logit')(x)
    return Model(inputs, out, name='CustomCNN')


def build_efficientnet_b0():
    base = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = layers.Input(shape=(224, 224, 3), name='input')
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs, out, name='EfficientNetB0')


def tensors(paths, model):
    return np.stack([C.load_tensor([p], model).numpy()[0] for p in paths]).astype(np.float32)


def dataset(x, y, seed, train):
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.float32)))
    if train:
        ds = ds.shuffle(1024, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(32)
    if train:
        aug = tf.keras.Sequential([layers.RandomFlip('horizontal'), layers.RandomRotation(0.1),
                                   layers.RandomTranslation(0.1, 0.1), layers.RandomZoom(0.1)], name='augment')
        ds = ds.map(lambda a, b: (aug(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def train(name, seed, xtr, ytr, xv, yv, ckpt):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed); tf.keras.utils.set_random_seed(seed)
    ds_tr, ds_v = dataset(xtr, ytr, seed, True), dataset(xv, yv, seed, False)
    model = build_custom_cnn() if name == 'CustomCNN' else build_efficientnet_b0()
    comp = lambda lr: model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='binary_crossentropy',
                                    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    patience = 4 if name == 'CustomCNN' else 5
    cbs = [tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True, monitor='val_auc', mode='max'),
           tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor='val_auc', mode='max', save_best_only=True)]
    comp(1e-4)
    h1 = model.fit(ds_tr, validation_data=ds_v, epochs=30, callbacks=cbs, verbose=0)
    hist = {'p1_epochs': len(h1.history['loss']), 'p1_best_val_auc': float(max(h1.history['val_auc']))}
    if name == 'EfficientNetB0':
        for l in model.layers:
            if isinstance(l, Model):
                l.trainable = True
        comp(1e-5)
        h2 = model.fit(ds_tr, validation_data=ds_v, epochs=30, callbacks=cbs, verbose=0)
        hist.update(p2_epochs=len(h2.history['loss']), p2_best_val_auc=float(max(h2.history['val_auc'])))
    return hist


def evaluate(name, ckpt, df, xs_all, seed_rng):
    model = tf.keras.models.load_model(ckpt, compile=False)
    ex = C.Explainer(model, [C.PAPER_LAYER[name]])
    fn = C.make_gradient_fn(ex)
    P, H = [], []
    for i in range(0, len(xs_all), 32):
        p, a, g = fn(tf.constant(xs_all[i:i + 32]))
        P.append(p.numpy()); H.append(C.gradcam(a[0], g[0]).numpy())
    d = df.copy(); d['prob_fake'] = np.concatenate(P)
    h = np.concatenate(H).astype(np.float64)
    r = {}
    for s in ['val', 'test', 'ood']:
        x = d[d.split == s]
        r[f'{s}_auc'] = float(roc_auc_score(x.label, x.prob_fake))
        r[f'{s}_balacc_0.5'] = float(balanced_accuracy_score(x.label, (x.prob_fake >= .5).astype(int)))
    v = d[d.split == 'val']; fpr, tpr, thr = roc_curve(v.label, v.prob_fake); t = float(thr[np.argmax(tpr - fpr)])
    r['youden_threshold'] = t
    for s in ['test', 'ood']:
        x = d[d.split == s]
        r[f'{s}_balacc_youden'] = float(balanced_accuracy_score(x.label, (x.prob_fake >= t).astype(int)))
    rows, valid, h56, c56 = E.spatial18(d, h, np.ones(len(d), bool), seed_rng)
    r['empty_maps'] = int((~valid).sum())
    r['spatial'] = {k: {'dz_agreement': rows[k]['dz_agreement'], 'diff': rows[k]['mean_diff'], 'ci': rows[k]['ci'], 'p': rows[k]['p_signflip'], 'n': rows[k]['n']}
                    for k in ['iou_0.5', 'centroid', 'spearman_map', 'emd_7x7']}
    de, _ = E.drift_error(d, valid, h56, c56, name, seed_rng, youden=t)
    r['drift_error'] = de
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--model', choices=C.MODELS, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    df = C.image_table(a.source_root, work / 'ood')
    tr = C.train_table(a.source_root)
    t0 = time.time()
    xtr = tensors(tr.resolved, a.model); ytr = tr.label.to_numpy()
    xs_all = tensors(df.resolved, a.model)
    v = (df.split == 'val').to_numpy(); xv, yv = xs_all[v], df.label.to_numpy()[v]
    print('loaded', time.time() - t0, flush=True)
    outp = C.RESULTS / f'exp_f_seeds_{a.model}.json'
    out = json.loads(outp.read_text()) if outp.exists() else {}
    for seed in a.seeds:
        if str(seed) in out:
            continue
        t1 = time.time()
        ck = work / 'seeds' / a.model / f'seed{seed}_best.keras'; ck.parent.mkdir(parents=True, exist_ok=True)
        hist = train(a.model, seed, xtr, ytr, xv, yv, ck)
        r = evaluate(a.model, ck, df, xs_all, np.random.default_rng(606))
        r['history'] = hist; r['train_seconds'] = time.time() - t1
        out[str(seed)] = r
        outp.write_text(json.dumps(out, indent=2, allow_nan=False))
        de = r['drift_error']
        print(a.model, seed, f"{r['train_seconds']:.0f}s", json.dumps(hist), f"test_auc={r['test_auc']:.3f} ood_auc={r['ood_auc']:.3f}",
              'rho@0.5 FFHQ/SD', de['0.5']['0']['rho'], de['0.5']['1']['rho'], 'rho@youden', de['val_youden']['0']['rho'], de['val_youden']['1']['rho'], flush=True)


if __name__ == '__main__':
    main()
