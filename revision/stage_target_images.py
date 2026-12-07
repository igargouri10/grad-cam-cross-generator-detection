"""Copy the 1,531 target images used in the paper from a local download of the Kaggle
dataset philosopher0808/real-vs-ai-generated-faces-dataset (version 1) into the layout the
inference script expects (<ood-root>/data/diffusion_faces/{fake,real}), checking every SHA-256.
Images are never redistributed with this repository.
Usage: python revision/stage_target_images.py --kaggle-root PATH/data_source/data_source --ood-root PATH/ood
"""
import argparse, hashlib, shutil
from pathlib import Path
import pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--kaggle-root',required=True); ap.add_argument('--ood-root',required=True); a=ap.parse_args()
man=pd.read_csv(Path(__file__).resolve().parent/'target_provenance_manifest.csv')
for r in man.itertuples():
    src=Path(a.kaggle_root)/r.source_relative_path; dst=Path(a.ood_root)/'data/diffusion_faces'/r.label/r.filename
    assert hashlib.sha256(src.read_bytes()).hexdigest()==r.sha256, f'hash mismatch: {src}'
    dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
print(f'staged {len(man)} verified images under', Path(a.ood_root)/'data/diffusion_faces')
