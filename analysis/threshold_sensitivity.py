"""Post-hoc threshold sensitivity: threshold chosen on SOURCE VALIDATION only (Youden J), then applied unchanged.
Usage: python threshold_sensitivity.py <revision_dir>"""
import json,sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, balanced_accuracy_score, confusion_matrix
root=Path(sys.argv[1]); out={}
for m in ['CustomCNN','EfficientNetB0']:
    d=pd.read_csv(root/'runs'/m/'predictions.csv'); v=d[d.split=='val']
    fpr,tpr,thr=roc_curve(v.label,v.prob_fake); j=np.argmax(tpr-fpr); t=float(thr[j])
    r={'threshold_val_youden':t,'val_prob_range':[float(v.prob_fake.min()),float(v.prob_fake.max())]}
    for s in ['val','test','ood']:
        x=d[d.split==s]; pred=(x.prob_fake>=t).astype(int)
        r[s]={'balanced_accuracy':float(balanced_accuracy_score(x.label,pred)),'accuracy':float((pred==x.label).mean()),'confusion':confusion_matrix(x.label,pred).tolist(),
              'prob_fake_mean_by_label':{str(k):float(g.prob_fake.mean()) for k,g in x.groupby('label')}}
    out[m]=r
print(json.dumps(out,indent=1)); (Path(__file__).parent/'threshold_sensitivity.json').write_text(json.dumps(out,indent=1))
