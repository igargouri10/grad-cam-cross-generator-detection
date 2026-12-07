"""Step 0a: hash-verify every source image in the split CSVs and every target image in the
target manifest against a local download, then stage the target images (via the
revision/stage_target_images.py layout) into a local working directory.

Images are read only; nothing is written next to the downloads, and no image is written to
the repository. Only counts go to analysis/results/images/step0_provenance.json.

Usage:
  python -I analysis/images/step0_provenance.py --source-root PATH/archive \
      --kaggle-root PATH/data_source/data_source --work PATH/_image_experiments
"""
import argparse, hashlib, json, shutil
from pathlib import Path, PureWindowsPath
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REV = REPO / 'revision'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-root', required=True, help='folder containing real_and_fake_face/ (CIPLAB v1)')
    ap.add_argument('--kaggle-root', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    src_root, kag, work = Path(a.source_root), Path(a.kaggle_root), Path(a.work)
    man = pd.read_csv(REV / 'source_sha256_manifest.csv')
    out = {'source': {}, 'target': {}}
    # Source: every image in train/val/test split CSVs, against source_sha256_manifest.csv
    rows = []
    for split in ['train', 'val', 'test']:
        d = pd.read_csv(REV / 'archive/recovered_outputs/splits' / f'{split}.csv')
        for p in d.path:
            q = PureWindowsPath(p)
            f = src_root / 'real_and_fake_face' / q.parent.name / q.name
            rows.append({'split': split, 'path': p, 'exists': f.is_file(), 'sha256': sha(f) if f.is_file() else None})
    r = pd.DataFrame(rows).merge(man, on=['split', 'path'], how='left', suffixes=('', '_manifest'))
    r['match'] = r.sha256 == r.sha256_manifest
    out['source'] = {'listed': len(r), 'found': int(r.exists.sum()), 'missing': int((~r.exists).sum()),
                     'sha256_match': int(r.match.sum()), 'sha256_mismatch': int((r.exists & ~r.match).sum()),
                     'by_split': {s: {'listed': int((r.split == s).sum()), 'match': int((r.match & (r.split == s)).sum())} for s in ['train', 'val', 'test']}}
    # Target: manifest rows against the Kaggle download, then stage with the published layout
    t = pd.read_csv(REV / 'target_provenance_manifest.csv')
    ok = missing = bad = 0
    for x in t.itertuples():
        f = kag / x.source_relative_path
        if not f.is_file():
            missing += 1
            continue
        if sha(f) != x.sha256:
            bad += 1
            continue
        ok += 1
        dst = work / 'ood/data/diffusion_faces' / x.label / x.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(f, dst)
    out['target'] = {'listed': len(t), 'sha256_match': ok, 'missing': missing, 'sha256_mismatch': bad,
                     'staged_to': 'work/ood/data/diffusion_faces (local only)'}
    # ood.csv must match the staged layout
    o = pd.read_csv(REV / 'archive/recovered_outputs/splits/ood.csv')
    out['target']['ood_csv_rows_resolved'] = int(sum((work / 'ood' / Path(*PureWindowsPath(p).parts)).is_file() for p in o.path))
    res = REPO / 'analysis/results/images'
    res.mkdir(parents=True, exist_ok=True)
    (res / 'step0_provenance.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    assert out['source']['sha256_match'] == out['source']['listed'] == 2041
    assert ok == len(t) == 1531 and out['target']['ood_csv_rows_resolved'] == 1531


if __name__ == '__main__':
    main()
