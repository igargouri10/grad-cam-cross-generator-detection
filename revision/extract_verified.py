"""Recompute predictions and Grad-CAM with identical bilinear input tensors.
Run with the recovered TensorFlow environment; never modifies archived results.
"""
import argparse, hashlib, json, time
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import tensorflow as tf

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ood-root',required=True)
    ap.add_argument('--model',choices=['CustomCNN','EfficientNetB0'],required=True)
    ap.add_argument('--source-root',help='Directory containing training_real and training_fake, for relocation')
    ap.add_argument('--overwrite',action='store_true',help='Explicitly replace this corrected model run')
    ap.add_argument('--batch',type=int,default=8); args=ap.parse_args()
    root=Path(__file__).resolve().parent; arc=root/'archive/recovered_outputs'
    out=root/'runs'/args.model; out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists() and not args.overwrite:
        raise SystemExit('Completed run exists; use --overwrite only for an intentional rerun.')
    ck=arc/'models'/('CustomCNN_v3_1_best.keras' if args.model=='CustomCNN' else 'EfficientNetB0_best.keras')
    model=tf.keras.models.load_model(ck,compile=False)
    conv=next((l for l in reversed(model.layers) if isinstance(l,tf.keras.layers.Conv2D)),None)
    if conv is not None:
        gm=tf.keras.Model(model.inputs,[conv.output,model.output]); head=[]
    else:
        base=next(l for l in model.layers if isinstance(l,tf.keras.Model))
        conv=next(l for l in reversed(base.layers) if isinstance(l,tf.keras.layers.Conv2D))
        gm=tf.keras.Model(base.inputs,[conv.output,base.output])
        head=model.layers[model.layers.index(base)+1:]
    @tf.function(reduce_retracing=True)
    def cam(x):
        with tf.GradientTape() as tape:
            a,p=gm(x,training=False)
            for l in head: p=l(p,training=False)
            score=p[:,0]
        g=tape.gradient(score,a)
        h=tf.nn.relu(tf.reduce_sum(a*tf.reduce_mean(g,axis=(1,2),keepdims=True),axis=-1))
        h=tf.math.divide_no_nan(h,tf.reduce_max(h,axis=(1,2),keepdims=True))
        return p[:,0],h
    def tensor(paths):
        x=tf.stack([tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(str(p)),channels=3),(224,224),method='bilinear') for p in paths])
        return x/255. if args.model=='CustomCNN' else x
    frames=[]
    for split in ['val','test','ood']:
        d=pd.read_csv(arc/'splits'/f'{split}.csv'); d['split']=split
        d['resolved']=[str(Path(args.ood_root).joinpath(*PureWindowsPath(p).parts)) if split=='ood' else p for p in d.path]
        if split!='ood' and args.source_root:
            d['resolved']=[str(Path(args.source_root)/PureWindowsPath(p).parent.name/PureWindowsPath(p).name) for p in d.path]
        frames.append(d)
    df=pd.concat(frames,ignore_index=True)
    assert all(Path(p).is_file() for p in df.resolved)
    x=tensor(df.resolved.iloc[:2]); bp,bh=cam(x); sp,sh=cam(x[:1])
    np.testing.assert_allclose(bp.numpy(),model(x,training=False).numpy()[:,0],atol=1e-5)
    np.testing.assert_allclose(bh.numpy()[0],sh.numpy()[0],atol=2e-4)
    np.testing.assert_allclose(bp.numpy()[0],sp.numpy()[0],atol=1e-5)
    print('PASS direct prediction and batch/singleton Grad-CAM equivalence',flush=True)
    probs=[]; maps=[]; start=time.time()
    for i in range(0,len(df),args.batch):
        p,h=cam(tensor(df.resolved.iloc[i:i+args.batch])); probs.extend(p.numpy()); maps.extend(h.numpy())
        if i%80==0: print(f'{args.model} {i}/{len(df)} {time.time()-start:.1f}s',flush=True)
    df['prob_fake']=probs; df['prediction']=(df.prob_fake>=.5).astype(int)
    df['correct']=(df.prediction==df.label).astype(int)
    df['image_sha256']=[digest(p) for p in df.resolved]
    df.to_csv(out/'predictions.csv',index=False)
    np.savez_compressed(out/'cams.npz',heatmaps=np.asarray(maps,dtype=np.float32))
    (out/'metadata.json').write_text(json.dumps({'model':args.model,'checkpoint_sha256':digest(ck),'tensorflow':tf.__version__,'parameters':model.count_params(),'layer':conv.name,'native_shape':list(maps[0].shape),'resize':'bilinear','target':'sigmoid fake probability','elapsed_seconds':time.time()-start,'batch_equivalence':'passed'},indent=2))
    print('COMPLETE',out,flush=True)
if __name__=='__main__': main()
