"""Independent consistency checks on the repaired scientific artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
stats=json.loads((ROOT/'runs/verified_statistics.json').read_text())
archive=pd.read_csv(ROOT/'archive/recovered_outputs/per_image_predictions.csv')
checks=[]
for model in stats:
    p=ROOT/'runs'/model;d=pd.read_csv(p/'predictions.csv'); h=np.load(p/'cams.npz')['heatmaps']
    assert len(d)==len(h)==2144
    assert d.groupby('split').size().to_dict()=={'ood':1531,'test':307,'val':306}
    assert np.isfinite(h).all() and h.min()>=0 and h.max()<=1.000001
    assert np.isfinite(d.prob_fake).all() and d.prob_fake.between(0,1).all()
    assert np.array_equal(d.prediction,(d.prob_fake>=.5).astype(int))
    assert np.array_equal(d.correct,(d.prediction==d.label).astype(int))
    for split,oldsplit in [('test','ciplab_test_id'),('ood','diffusion_test_ood')]:
        sub=d[d.split==split];old=archive[(archive.model==model)&(archive.split==oldsplit)]
        joined=sub.merge(old,on='path',validate='one_to_one');assert len(joined)==len(sub)
        # Float backend roundoff is allowed, but every per-image label must agree.
        np.testing.assert_allclose(joined.prob_fake,joined.y_prob,atol=2e-5)
        assert np.array_equal(joined.label,joined.y_true)
        # Independent Mann-Whitney/rank-sum AUC calculation.
        ranks=sub.prob_fake.rank(method='average');n1=int(sub.label.sum());n0=len(sub)-n1
        auc=(ranks[sub.label==1].sum()-n1*(n1+1)/2)/(n1*n0)
        assert abs(auc-stats[model][split]['auc'])<1e-12
        assert sum(map(sum,stats[model][split]['confusion']))==len(sub)
    trip=pd.read_csv(p/'triplets_seed0.csv');assert len(trip)==72
    assert len(set(trip.anchor)|set(trip.within_partner))==144
    assert len(set(trip.target_partner))==72
    assert set(trip.anchor).isdisjoint(trip.within_partner)
    for key in ['paired_iou_0.3','paired_iou_0.5','paired_iou_0.7']:
        t=stats[model][key];assert abs(t['cross']-t['within']-t['mean_cross_minus_within'])<1e-12
        assert t['holm_p']>=t['sign_permutation_p']
    checks.append(model+': counts, maps, labels, archived predictions, independent AUC, disjoint pairing, paired summaries PASS')
prov=json.loads((ROOT/'provenance_verification.json').read_text());assert prov['matched']==prov['target_files']==1531
assert prov['exact_source_target_overlaps']==[]
checks.append('Target provenance and exact cross-domain duplicate audit PASS')
# Values as printed in the paper (abstract and Table 2), rounded to three decimals.
PAPER={('EfficientNetB0','test','auc'):0.799,('EfficientNetB0','ood','auc'):0.394,
       ('CustomCNN','test','auc'):0.513,('CustomCNN','ood','auc'):0.675,
       ('EfficientNetB0','drift_error','0'):-0.506,('EfficientNetB0','drift_error','1'):0.444,
       ('EfficientNetB0','drift_error','all'):0.154}
for (model,k1,k2),v in PAPER.items():
    got=stats[model][k1][k2]['rho'] if k1=='drift_error' else stats[model][k1][k2]
    assert round(got,3)==v,(model,k1,k2,got,v)
holm=[stats[m][k]['holm_p'] for m in stats for k in ['paired_iou_0.3','paired_iou_0.5','paired_iou_0.7','paired_centroid']]
assert len(holm)==8 and min(holm)>=0.05
checks.append('Paper headline values (ROC-AUC, drift-error rho) and no Holm-significant spatial test PASS')
(ROOT/'validation_report.json').write_text(json.dumps({'checks':checks},indent=2));print('\n'.join(checks))
