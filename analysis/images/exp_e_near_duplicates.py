"""Experiment E (post hoc): image-level near-duplicate audit with perceptual hashes.

No face recognition or identity model is used. Each image gets two 64-bit hashes computed from
its grayscale pixels: pHash (32x32 grayscale, 2-D DCT-II, top-left 8x8 block thresholded at its
median) and dHash (9x8 grayscale, sign of horizontal neighbour differences). Hashes are also
computed for the horizontally mirrored image, and a pair's distance is the minimum over the
unmirrored/mirrored combination.

Pre-stated definition: a near-duplicate pair has pHash Hamming distance <= 8 AND dHash Hamming
distance <= 8 (of 64 bits). Counts at other thresholds are reported as sensitivity. Every
candidate pair is also given a pixel-level check (Pearson correlation of 64x64 grayscale
thumbnails), reported as a distribution.

Outputs: aggregate counts only, analysis/results/images/exp_e_near_duplicates.json. The pair list
(file names) stays in the local work directory.

Usage: python -I analysis/images/exp_e_near_duplicates.py --source-root PATH/archive --work PATH/_image_experiments
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
from sklearn.metrics import roc_auc_score
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))  # own helpers (python -I drops the script dir)
import camlib as C


def hashes(img):
    g = img.convert('L')
    out = {}
    for flip in [False, True]:
        h = g.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else g
        a = np.asarray(h.resize((32, 32), Image.Resampling.LANCZOS), np.float64)
        d = dct(dct(a, axis=0, norm='ortho'), axis=1, norm='ortho')[:8, :8]
        ph = (d > np.median(d)).ravel()
        b = np.asarray(h.resize((9, 8), Image.Resampling.LANCZOS), np.float64)
        dh = (b[:, 1:] > b[:, :-1]).ravel()
        out['m' if flip else 'o'] = (np.packbits(ph), np.packbits(dh))
    thumb = np.asarray(g.resize((64, 64), Image.Resampling.LANCZOS), np.float64).ravel()
    return out, thumb


POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def hamming(A, B):
    """A: n x 8 uint8, B: m x 8 uint8 -> n x m distances."""
    return POP[A[:, None, :] ^ B[None, :, :]].sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    df = pd.concat([C.train_table(a.source_root), C.image_table(a.source_root, work / 'ood')], ignore_index=True)
    df['group'] = np.where(df.split == 'ood', np.where(df.label == 1, 'target_SD', 'target_FFHQ'), df.split)
    P, D, Pm, Dm, T = [], [], [], [], []
    for p in df.resolved:
        with Image.open(p) as im:
            h, t = hashes(im)
        P.append(h['o'][0]); D.append(h['o'][1]); Pm.append(h['m'][0]); Dm.append(h['m'][1]); T.append(t)
    P, D, Pm, Dm, T = map(np.stack, [P, D, Pm, Dm, T])
    dp = np.minimum(hamming(P, P), hamming(P, Pm))
    dd = np.minimum(hamming(D, D), hamming(D, Dm))
    n = len(df)
    iu = np.triu_indices(n, 1)
    dpu, ddu = dp[iu], dd[iu]
    g = df.group.to_numpy()
    groups = ['train', 'val', 'test', 'target_SD', 'target_FFHQ']
    res = {'n_images': n, 'definition': 'pHash<=8 and dHash<=8 (64-bit), mirror-invariant', 'by_group_pair': {}, 'sensitivity': {}}
    near = (dpu <= 8) & (ddu <= 8)
    gi, gj = g[iu[0]], g[iu[1]]
    for x in groups:
        for y in groups[groups.index(x):]:
            m = ((gi == x) & (gj == y)) | ((gi == y) & (gj == x))
            res['by_group_pair'][f'{x}--{y}'] = {'pairs_compared': int(m.sum()), 'near_duplicate_pairs': int((near & m).sum())}
    for t in [0, 2, 4, 6, 8, 10, 12]:
        res['sensitivity'][f'both<={t}'] = int(((dpu <= t) & (ddu <= t)).sum())
        res['sensitivity'][f'phash<={t}'] = int((dpu <= t).sum())
    # pixel check for candidate pairs
    k = np.flatnonzero(near)
    Tn = (T - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)
    corr = np.array([np.mean(Tn[iu[0][q]] * Tn[iu[1][q]]) for q in k]) if len(k) else np.array([])
    rand = np.random.default_rng(1).integers(0, n, (2000, 2)); rand = rand[rand[:, 0] != rand[:, 1]]
    rc = np.array([np.mean(Tn[i] * Tn[j]) for i, j in rand])
    res['pixel_corr_candidates'] = {'n': int(len(k)), 'quantiles_0_25_50_75_100': np.quantile(corr, [0, .25, .5, .75, 1]).tolist() if len(k) else None,
                                    'share_above_0.9': float((corr > .9).mean()) if len(k) else None}
    res['pixel_corr_random_pairs'] = {'n': int(len(rc)), 'quantiles_0_25_50_75_100': np.quantile(rc, [0, .25, .5, .75, 1]).tolist(), 'q99': float(np.quantile(rc, .99))}
    # images (not pairs) with a near-duplicate in another group of interest
    nearmat = (dp <= 8) & (dd <= 8)
    np.fill_diagonal(nearmat, False)
    imgs = {}
    for x, ys in [('test', ['train']), ('val', ['train']), ('test', ['train', 'val']), ('target_SD', ['train', 'val', 'test']),
                  ('target_FFHQ', ['train', 'val', 'test']), ('target_SD', ['target_FFHQ'])]:
        rows = np.flatnonzero(g == x); cols = np.isin(g, ys)
        imgs[f'{x}_with_near_dup_in_{"+".join(ys)}'] = int(nearmat[np.ix_(rows, cols)].any(1).sum())
    for x in groups:
        rows = np.flatnonzero(g == x)
        imgs[f'{x}_with_near_dup_within_group'] = int(nearmat[np.ix_(rows, rows)].any(1).sum())
    res['images_with_near_duplicates'] = imgs
    # label structure of within-source near-duplicate pairs (e.g. a composite and its real original)
    lab = df.label.to_numpy()
    src = np.isin(gi, ['train', 'val', 'test']) & np.isin(gj, ['train', 'val', 'test']) & near
    res['source_pairs_by_labels'] = {'real-real': int((src & (lab[iu[0]] == 0) & (lab[iu[1]] == 0)).sum()),
                                     'fake-fake': int((src & (lab[iu[0]] == 1) & (lab[iu[1]] == 1)).sum()),
                                     'real-fake': int((src & (lab[iu[0]] != lab[iu[1]])).sum())}
    # post hoc: source-test ROC-AUC without test images that have a near-duplicate in train or val
    test_rows = np.flatnonzero(g == 'test')
    leak = nearmat[np.ix_(test_rows, np.flatnonzero(np.isin(g, ['train', 'val'])))].any(1)
    res['test_auc_excluding_leaked'] = {}
    for m in C.MODELS:
        pr = pd.read_csv(C.REV / 'runs' / m / 'predictions.csv')
        pt = pr[pr.split == 'test'].reset_index(drop=True)
        assert (pt.path.to_numpy() == df.path.to_numpy()[test_rows]).all()
        y, p = pt.label.to_numpy(), pt.prob_fake.to_numpy()
        keep = ~leak
        r = {'n_all': int(len(y)), 'auc_all': float(roc_auc_score(y, p)), 'n_kept': int(keep.sum())}
        if len(np.unique(y[keep])) == 2:
            r['auc_kept'] = float(roc_auc_score(y[keep], p[keep]))
            rng = np.random.default_rng(55)
            yk, pk = y[keep], p[keep]
            b = []
            for _ in range(2000):
                i = np.concatenate([rng.choice(np.flatnonzero(yk == c), (yk == c).sum()) for c in [0, 1]])
                b.append(roc_auc_score(yk[i], pk[i]))
            r['auc_kept_ci'] = np.quantile(b, [.025, .975]).tolist()
        res['test_auc_excluding_leaked'][m] = r
    pairs = pd.DataFrame({'i': df.path.to_numpy()[iu[0][k]], 'gi': gi[k], 'j': df.path.to_numpy()[iu[1][k]], 'gj': gj[k],
                          'phash': dpu[k], 'dhash': ddu[k], 'pixel_corr': corr})
    pairs.to_csv(work / 'near_duplicate_pairs.csv', index=False)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'exp_e_near_duplicates.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
