"""Retrospective, fixed-checkpoint analysis. Image-bootstrap intervals only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from PIL import Image

ROOT=Path(__file__).resolve().parent
RNG=np.random.default_rng(20260928)
def ci(values): return np.quantile(values,[.025,.975]).tolist()
def auc_interval(y,p):
    groups=[np.flatnonzero(y==c) for c in [0,1]]
    vals=[]
    for _ in range(2000):
        idx=np.concatenate([RNG.choice(g,len(g),replace=True) for g in groups])
        vals.append(roc_auc_score(y[idx],p[idx]))
    return ci(vals)
def rho_interval(x,y):
    if len(np.unique(y))<2 or len(np.unique(x))<2:return {'rho':None,'ci':None,'n':len(x)}
    vals=[]
    for _ in range(2000):
        ix=RNG.integers(0,len(x),len(x)); r=spearmanr(x[ix],y[ix]).statistic
        if np.isfinite(r):vals.append(r)
    return {'rho':float(spearmanr(x,y).statistic),'ci':ci(vals),'n':len(x)}
def centroid(h):
    yy,xx=np.indices(h.shape[1:]); mass=h.sum((1,2))
    return np.stack([(h*xx).sum((1,2)),(h*yy).sum((1,2))],axis=1)/np.where(mass>0,mass,np.nan)[:,None]/(h.shape[1]-1)
def paired_summary(d):
    d=d[np.isfinite(d)]; n=len(d)
    if not n:return {'n':0}
    boot=np.mean(d[RNG.integers(0,n,(10000,n))],axis=1)
    null=np.mean(d*RNG.choice([-1,1],(20000,n)),axis=1)
    return {'n':n,'mean_cross_minus_within':float(d.mean()),'ci':ci(boot),'sign_permutation_p':float((1+(abs(null)>=abs(d.mean())).sum())/20001)}
def main():
    results={}
    for name in ['CustomCNN','EfficientNetB0']:
        folder=ROOT/'runs'/name; df=pd.read_csv(folder/'predictions.csv'); h=np.load(folder/'cams.npz')['heatmaps']
        # Common 56x56 geometry; preserve native resolution in metadata.
        h=np.stack([np.asarray(Image.fromarray(a).resize((56,56),Image.Resampling.BILINEAR)) for a in h])
        c=centroid(h); valid=np.isfinite(c).all(1); result={'empty_maps':{s:int(((df.split==s)&~valid).sum()) for s in ['val','test','ood']}}
        for split in ['test','ood']:
            d=df[df.split==split]; y=d.label.to_numpy(); p=d.prob_fake.to_numpy()
            result[split]={'n':len(d),'auc':roc_auc_score(y,p),'auc_ci':auc_interval(y,p),'accuracy':float(d.correct.mean()),'balanced_accuracy':balanced_accuracy_score(y,d.prediction),'confusion':confusion_matrix(y,d.prediction).tolist()}
        # Separate source changes for positives and negatives using shared controls.
        cross={}
        for real in ['test','ood']:
            for fake in ['test','ood']:
                d=df[((df.split==real)&(df.label==0))|((df.split==fake)&(df.label==1))]
                cross[f'real_{real}_fake_{fake}']=roc_auc_score(d.label,d.prob_fake)
        result['source_factor_auc']=cross
        idx=np.flatnonzero((df.split=='test')&(df.label==1)); target=np.flatnonzero((df.split=='ood')&(df.label==1))
        summaries=[]; rows=[]
        for seed in range(100):
            rng=np.random.default_rng(seed); ids=rng.permutation(idx); a,b=ids[:72],ids[72:144]; t=rng.choice(target,72,replace=False)
            rec={'seed':seed}
            for tau in [.3,.5,.7]:
                masks=h>=tau
                def iou(u,v):
                    union=(masks[u]|masks[v]).sum((1,2)); inter=(masks[u]&masks[v]).sum((1,2))
                    return np.where(valid[u]&valid[v]&(union>0),inter/np.maximum(union,1),np.nan)
                w,x=iou(a,b),iou(a,t); rec[f'iou_{tau}_difference']=float(np.nanmean(x-w))
                if seed==0:
                    result[f'paired_iou_{tau}']=paired_summary(x-w)
                    complete=np.isfinite(w)&np.isfinite(x)
                    result[f'paired_iou_{tau}'].update(within=float(np.mean(w[complete])),cross=float(np.mean(x[complete])))
            dw=np.linalg.norm(c[a]-c[b],axis=1)/np.sqrt(2); dx=np.linalg.norm(c[a]-c[t],axis=1)/np.sqrt(2)
            rec['centroid_difference']=float(np.nanmean(dx-dw)); summaries.append(rec)
            if seed==0:
                result['paired_centroid']=paired_summary(dx-dw)
                for j in range(72):rows.append({'anchor':df.path[a[j]],'within_partner':df.path[b[j]],'target_partner':df.path[t[j]]})
        pd.DataFrame(rows).to_csv(folder/'triplets_seed0.csv',index=False)
        pd.DataFrame(summaries).to_csv(folder/'pairing_sensitivity.csv',index=False)
        result['pairing_sensitivity']={key:{'median':float(np.median([r[key] for r in summaries])),'range':[float(min(r[key] for r in summaries)),float(max(r[key] for r in summaries))]} for key in summaries[0] if key!='seed'}
        ref=h[(df.split=='val')&(df.label==1)&valid].mean(0)
        refc=centroid(ref[None])[0]; drift=np.linalg.norm(c-refc,axis=1)/np.sqrt(2)
        df['drift']=drift; df['valid_cam']=valid; df.to_csv(folder/'analysis_per_image.csv',index=False)
        result['drift_error']={}
        for label in ['all',0,1]:
            keep=(df.split=='ood')&valid
            if label!='all':keep &= df.label==label
            d=df[keep]; e=1-d.correct.to_numpy(); x=drift[keep]
            stats=rho_interval(x,e)
            stats['error_auc']=roc_auc_score(e,x) if len(np.unique(e))==2 else None
            stats['uncertainty_error_auc']=roc_auc_score(e,-abs(d.prob_fake-.5)) if len(np.unique(e))==2 else None
            result['drift_error'][str(label)]=stats
        results[name]=result
    tests=[results[n][k] for n in results for k in ['paired_iou_0.3','paired_iou_0.5','paired_iou_0.7','paired_centroid']]
    ordered=sorted(tests,key=lambda x:x['sign_permutation_p']); prev=0
    for i,t in enumerate(ordered):
        prev=max(prev,min(1,(len(tests)-i)*t['sign_permutation_p'])); t['holm_p']=prev
    (ROOT/'runs/verified_statistics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
