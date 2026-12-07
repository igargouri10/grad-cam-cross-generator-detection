"""Descriptive spatial-resolution and alignment controls, no extra hypothesis tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
root=Path(__file__).resolve().parent
results={}
for model in ['CustomCNN','EfficientNetB0']:
    folder=root/'runs'/model; df=pd.read_csv(folder/'predictions.csv'); native=np.load(folder/'cams.npz')['heatmaps']
    ids=np.flatnonzero((df.split=='test')&(df.label==1)); target=np.flatnonzero((df.split=='ood')&(df.label==1))
    rng=np.random.default_rng(0); ids=rng.permutation(ids); a,b=ids[:72],ids[72:144]; t=rng.choice(target,72,replace=False)
    valid=native.sum((1,2))>0; complete=valid[a]&valid[b]&valid[t]; a,b,t=a[complete],b[complete],t[complete]
    controls={}
    for size in [7,56,224]:
        select=np.concatenate([a,b,t]); h=np.stack([np.asarray(Image.fromarray(native[i]).resize((size,size),Image.Resampling.BILINEAR)) for i in select]); masks=h>=.5; ma,mb,mt=np.split(masks,3)
        def overlap(x,y):
            u=(x|y).sum((1,2)); return (x&y).sum((1,2))/np.maximum(u,1)
        record={'n':len(a),'within':float(overlap(ma,mb).mean()),'cross':float(overlap(ma,mt).mean()),'mean_mask_fraction':float(masks.mean())}
        record['cross_minus_within']=record['cross']-record['within']
        if size==56:
            nullw=[]; nullt=[]; rng=np.random.default_rng(2026)
            for _ in range(100):
                wb=np.stack([np.roll(x,tuple(rng.integers(0,size,2)),axis=(0,1)) for x in mb]); wt=np.stack([np.roll(x,tuple(rng.integers(0,size,2)),axis=(0,1)) for x in mt])
                nullw.append(overlap(ma,wb).mean()); nullt.append(overlap(ma,wt).mean())
            record['translated_partner_mean_iou']={'within':float(np.mean(nullw)),'cross':float(np.mean(nullt))}
        controls[str(size)]=record
    results[model]=controls
(root/'runs/spatial_controls.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
