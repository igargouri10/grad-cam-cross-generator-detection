"""Step 0b: reproduction gate. Recompute fake probabilities and Grad-CAM maps for both
checkpoints from the hash-verified images and compare them with the archived run
(revision/runs/*/predictions.csv and cams.npz). Downstream experiments run only if this passes
(|dp| < 1e-3 for every image, per-image CAM correlation > 0.999 for every nonempty map).

Usage: python -I analysis/images/step0_reproduce.py --source-root PATH/archive --work PATH/_image_experiments
"""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))  # own helpers (python -I drops the script dir)
import camlib as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    work = Path(a.work)
    df = C.image_table(a.source_root, work / 'ood')
    out = {'platform': platform.platform(), 'python': platform.python_version(), 'tensorflow': tf.__version__,
           'keras': tf.keras.__version__ if hasattr(tf.keras, '__version__') else None, 'numpy': np.__version__}
    for name in C.MODELS:
        model = C.load_model(name)
        ex = C.Explainer(model, [C.PAPER_LAYER[name]])
        fn = C.make_gradient_fn(ex)
        probs, maps = [], []
        t0 = time.time()
        for i in range(0, len(df), a.batch):
            x = C.load_tensor(df.resolved.iloc[i:i + a.batch], name)
            p, acts, grads = fn(x)
            probs.append(p.numpy()); maps.append(C.gradcam(acts[0], grads[0]).numpy())
        probs = np.concatenate(probs); maps = np.concatenate(maps)
        d = work / 'repro' / name
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / 'gradcam.npz', heatmaps=maps.astype(np.float32), prob_fake=probs.astype(np.float32))
        ref = pd.read_csv(C.REV / 'runs' / name / 'predictions.csv')
        assert (ref.path == df.path).all()
        rh = np.load(C.REV / 'runs' / name / 'cams.npz')['heatmaps']
        dp = np.abs(probs - ref.prob_fake.to_numpy())
        ne = (rh.reshape(len(rh), -1).max(1) > 0) & (maps.reshape(len(maps), -1).max(1) > 0)
        corr = np.array([np.corrcoef(u.ravel(), v.ravel())[0, 1] if ne[k] and u.std() > 0 and v.std() > 0 else np.nan
                         for k, (u, v) in enumerate(zip(maps, rh))])
        empty_ref = int((rh.reshape(len(rh), -1).max(1) == 0).sum()); empty_new = int((maps.reshape(len(maps), -1).max(1) == 0).sum())
        pred_agree = int(((probs >= .5).astype(int) == ref.prediction.to_numpy()).sum())
        r = {'n': len(df), 'max_abs_dprob': float(dp.max()), 'mean_abs_dprob': float(dp.mean()),
             'decisions_identical': pred_agree, 'cam_max_abs_diff': float(np.abs(maps - rh).max()),
             'cam_corr_min': float(np.nanmin(corr)), 'cam_corr_median': float(np.nanmedian(corr)),
             'cams_compared': int(np.isfinite(corr).sum()), 'empty_maps_archived': empty_ref, 'empty_maps_reproduced': empty_new,
             'empty_maps_same_images': bool(((rh.reshape(len(rh), -1).max(1) == 0) == (maps.reshape(len(maps), -1).max(1) == 0)).all()),
             'seconds': time.time() - t0}
        r['pass'] = bool(r['max_abs_dprob'] < 1e-3 and r['cam_corr_min'] > 0.999 and r['empty_maps_same_images'])
        out[name] = r
        print(name, json.dumps(r, indent=1), flush=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'step0_reproduction.json').write_text(json.dumps(out, indent=2))
    if not all(out[n]['pass'] for n in C.MODELS):
        raise SystemExit('REPRODUCTION GATE FAILED')
    print('REPRODUCTION GATE PASSED')


if __name__ == '__main__':
    main()
