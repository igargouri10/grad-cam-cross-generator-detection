"""Shared helpers for the image-based experiments (analysis/images/).

Preprocessing, the target score and the Grad-CAM definition are copied from
revision/extract_verified.py: JPEG decoded to 3 channels, bilinear resize to 224x224
(TensorFlow), /255 for CustomCNN and raw 0-255 for EfficientNet-B0 (its saved model contains
the preprocessing layers); the explained score is the sigmoid fake probability; maps are
ReLU-ed and divided by their maximum (an all-zero map is "empty").

Images are only read. Per-image outputs are written to a local working directory outside the
repository; only aggregate statistics are written to analysis/results/images/.
"""
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import tensorflow as tf

REPO = Path(__file__).resolve().parents[2]
REV = REPO / 'revision'
ARC = REV / 'archive/recovered_outputs'
RESULTS = REPO / 'analysis/results/images'
CKPT = {'CustomCNN': 'CustomCNN_v3_1_best.keras', 'EfficientNetB0': 'EfficientNetB0_best.keras'}
PAPER_LAYER = {'CustomCNN': 'conv_final', 'EfficientNetB0': 'top_conv'}
MODELS = ['CustomCNN', 'EfficientNetB0']


def load_model(name):
    return tf.keras.models.load_model(ARC / 'models' / CKPT[name], compile=False)


def image_table(source_root, ood_root):
    """Rows in the exact order of revision/runs/*/predictions.csv (val, test, ood)."""
    frames = []
    for split in ['val', 'test', 'ood']:
        d = pd.read_csv(ARC / 'splits' / f'{split}.csv')
        d['split'] = split
        if split == 'ood':
            d['resolved'] = [str(Path(ood_root).joinpath(*PureWindowsPath(p).parts)) for p in d.path]
        else:
            d['resolved'] = [str(Path(source_root) / 'real_and_fake_face' / PureWindowsPath(p).parent.name / PureWindowsPath(p).name) for p in d.path]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    assert all(Path(p).is_file() for p in df.resolved)
    return df


def train_table(source_root):
    d = pd.read_csv(ARC / 'splits/train.csv')
    d['split'] = 'train'
    d['resolved'] = [str(Path(source_root) / 'real_and_fake_face' / PureWindowsPath(p).parent.name / PureWindowsPath(p).name) for p in d.path]
    return d


def load_tensor(paths, model_name):
    """Identical to extract_verified.tensor()."""
    x = tf.stack([tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(str(p)), channels=3), (224, 224), method='bilinear') for p in paths])
    return x / 255. if model_name == 'CustomCNN' else x


class Explainer:
    """Feature extractor for one or more layers plus the fake-probability head.

    For EfficientNet-B0 the convolutional base is a nested functional model; as in
    extract_verified.py the features are taken inside the base and the remaining top layers
    are applied afterwards."""

    def __init__(self, model, layer_names):
        self.model = model
        nested = [l for l in model.layers if isinstance(l, tf.keras.Model)]
        if nested:
            base = nested[0]
            outs = [base.get_layer(n).output for n in layer_names]
            self.fm = tf.keras.Model(base.inputs, outs + [base.output])
            self.head = model.layers[model.layers.index(base) + 1:]
        else:
            outs = [model.get_layer(n).output for n in layer_names]
            self.fm = tf.keras.Model(model.inputs, outs + [model.output])
            self.head = []
        self.n = len(layer_names)

    def forward(self, x):
        o = self.fm(x, training=False)
        acts, p = list(o[:-1]), o[-1]
        for l in self.head:
            p = l(p, training=False)
        return acts, p[:, 0]


def normalize(h):
    h = tf.nn.relu(h)
    return tf.math.divide_no_nan(h, tf.reduce_max(h, axis=(1, 2), keepdims=True))


def make_gradient_fn(expl):
    @tf.function(reduce_retracing=True)
    def fn(x):
        with tf.GradientTape() as tape:
            acts, p = expl.forward(x)
        grads = tape.gradient(p, acts)
        return p, acts, grads
    return fn


def gradcam(a, g):
    return normalize(tf.reduce_sum(a * tf.reduce_mean(g, axis=(1, 2), keepdims=True), axis=-1))


def gradcampp(a, g):
    """Grad-CAM++ (Chattopadhay et al. 2018) with the usual exponential-score closed form
    (as in pytorch-grad-cam / tf-keras-vis): alpha = g^2 / (2 g^2 + sum(A) g^3)."""
    g2, g3 = g ** 2, g ** 3
    s = tf.reduce_sum(a, axis=(1, 2), keepdims=True)
    den = 2 * g2 + s * g3
    alpha = tf.math.divide_no_nan(g2, tf.where(tf.abs(den) > 0, den, tf.ones_like(den)))
    w = tf.reduce_sum(alpha * tf.nn.relu(g), axis=(1, 2), keepdims=True)
    return normalize(tf.reduce_sum(a * w, axis=-1))


def layercam(a, g):
    """LayerCAM (Jiang et al. 2021): ReLU(sum_k ReLU(g_k(i,j)) A_k(i,j))."""
    return normalize(tf.reduce_sum(a * tf.nn.relu(g), axis=-1))


def resize_maps(h, size):
    """Bilinear resampling without renormalization (PIL, as in analyze_verified.py)."""
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(np.asarray(m, np.float32)).resize((size, size), Image.Resampling.BILINEAR)) for m in h])
