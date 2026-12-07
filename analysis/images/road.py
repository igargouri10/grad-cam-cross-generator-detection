"""Noisy linear imputation for ROAD (Rong et al. 2022), NumPy/SciPy only.

Each removed pixel is constrained to equal the weighted mean of its 8 neighbours (weight 1/6 for
the four direct neighbours and 1/12 for the four diagonal ones, renormalized at borders); kept
pixels are fixed. The sparse system is solved once per image and removal mask for all three
channels, and Gaussian noise (SD 0.01 on the [0, 1] intensity scale) is added to the imputed
pixels, as in the reference implementation's NoisyLinearImputer.
The system is multiplied row-wise by the neighbour-weight sums, which makes it a symmetric
positive-definite graph Laplacian with Dirichlet conditions at the kept pixels (same solution);
it is solved exactly by sparse LU (SuperLU, minimum-degree ordering on A+A^T).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

OFFS = [(-1, 0, 1 / 6), (1, 0, 1 / 6), (0, -1, 1 / 6), (0, 1, 1 / 6), (-1, -1, 1 / 12), (-1, 1, 1 / 12), (1, -1, 1 / 12), (1, 1, 1 / 12)]


def impute(img, removed, rng, noise=0.01):
    """img: H x W x 3 float in [0, 1]; removed: H x W bool. Returns imputed copy."""
    H, W = removed.shape
    out = img.copy()
    ys, xs = np.nonzero(removed)
    n = len(ys)
    if n == 0:
        return out
    var_id = -np.ones((H, W), np.int64)
    var_id[ys, xs] = np.arange(n)
    rows, cols, vals = [], [], []
    b = np.zeros((n, 3))
    wsum = np.zeros(n)
    for dy, dx, w in OFFS:
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        i = np.flatnonzero(ok)
        wsum[i] += w
        nb = var_id[y2[i], x2[i]]
        unk = nb >= 0
        rows.append(i[unk]); cols.append(nb[unk]); vals.append(-np.full(unk.sum(), w))
        kn = ~unk
        b[i[kn]] += w * img[y2[i][kn], x2[i][kn]]
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(wsum)
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    sol = splu(A, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True)).solve(b)
    out[ys, xs] = np.clip(sol + rng.normal(0, noise, sol.shape), 0, 1)
    return out


def road_batch(args):
    """Worker: (img01, order, fracs, seed) -> array [2 * len(fracs), H, W, 3] (MoRF then LeRF)."""
    img, order, fracs, seed = args
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]
    res = []
    for mode in ['morf', 'lerf']:
        for f in fracs:
            k = int(round(f * H * W))
            sel = order[:k] if mode == 'morf' else order[::-1][:k]
            m = np.zeros(H * W, bool); m[sel] = True
            res.append(impute(img, m.reshape(H, W), rng))
    return np.stack(res).astype(np.float32)
