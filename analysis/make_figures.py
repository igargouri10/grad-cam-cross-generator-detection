"""Regenerate manuscript figures from revision/runs (aggregate data only; no face images).
Usage: python make_figures.py <revision_dir> <figure_out_dir>"""
import json,sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib, matplotlib.ticker; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
R=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True)
C={'CustomCNN':'#257de0','EfficientNetB0':'#f47230'}; NAME={'CustomCNN':'CustomCNN','EfficientNetB0':'EfficientNet-B0'}
INK='#191919'; INK2='#666666'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,'savefig.dpi':300,'pdf.fonttype':42})
seq=LinearSegmentedColormap.from_list('blue',['#ffffff','#cce3fd','#84b9f3','#338ced','#1757ac','#0e3d7e'])
S=json.loads((R/'runs/verified_statistics.json').read_text())
# Fig 1: mean nonempty Grad-CAM maps per checkpoint and subset (56x56 grid)
groups=[('val',1,'Validation fake\n(drift reference)'),('test',1,'Source-test\nmanipulated'),('ood',1,'Target\nSD-labeled'),('test',0,'Source-test\nreal'),('ood',0,'Target\nFFHQ-labeled')]
fig,ax=plt.subplots(2,5,figsize=(6.6,2.9),constrained_layout=True)
for i,m in enumerate(['CustomCNN','EfficientNetB0']):
    d=pd.read_csv(R/'runs'/m/'predictions.csv'); h=np.load(R/'runs'/m/'cams.npz')['heatmaps']
    h=np.stack([np.asarray(Image.fromarray(a).resize((56,56),Image.Resampling.BILINEAR)) for a in h]); ok=h.sum((1,2))>0
    for j,(s,l,t) in enumerate(groups):
        sel=(d.split==s).to_numpy()&(d.label==l).to_numpy()&ok; im=ax[i,j].imshow(h[sel].mean(0),cmap=seq,vmin=0,vmax=1)
        ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
        for sp in ax[i,j].spines.values(): sp.set_visible(False)
        if i==0: ax[i,j].set_title(t,fontsize=7.5,color=INK)
        ax[i,j].set_xlabel(f'n = {sel.sum()}',fontsize=6.5,color=INK2,labelpad=1)
    ax[i,0].set_ylabel(NAME[m],fontsize=8,color=INK)
cb=fig.colorbar(im,ax=ax,shrink=0.8,pad=0.01); cb.set_label('Mean normalized Grad-CAM',fontsize=7); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
fig.savefig(O/'fig1_mean_gradcam.pdf'); fig.savefig(O/'fig1_mean_gradcam.png'); plt.close(fig)
# Fig 2: pairing sensitivity over 100 seeds
fig,ax=plt.subplots(1,2,figsize=(6.6,2.2),constrained_layout=True)
for k,(col,lab) in enumerate([('iou_0.5_difference','IoU difference at threshold 0.5\n(cross minus within)'),('centroid_difference','Centroid-displacement difference\n(cross minus within)')]):
    for r,m in enumerate(['CustomCNN','EfficientNetB0']):
        v=pd.read_csv(R/'runs'/m/'pairing_sensitivity.csv')[col].to_numpy(); y=r+np.random.default_rng(1).uniform(-.18,.18,len(v))
        ax[k].scatter(v,y,s=9,color=C[m],alpha=.55,linewidths=0)
        ax[k].plot([np.median(v)]*2,[r-.3,r+.3],color=INK,lw=1.2)
        ax[k].scatter([v[0]],[r],marker='D',s=22,facecolor='white',edgecolor=INK,lw=.9,zorder=3)
    ax[k].axvline(0,color=INK2,lw=.6,ls=(0,(3,2))); ax[k].set_yticks([0,1]); ax[k].set_yticklabels([NAME['CustomCNN'],NAME['EfficientNetB0']] if k==0 else ['',''])
    ax[k].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)); ax[k].set_xlabel(lab); ax[k].set_ylim(-.5,1.5); ax[k].grid(axis='x',color='#e6e6e6',lw=.5); ax[k].set_axisbelow(True)
fig.savefig(O/'fig2_pairing_sensitivity.pdf'); fig.savefig(O/'fig2_pairing_sensitivity.png'); plt.close(fig)
# Fig 3: target drift by class and correctness
fig,ax=plt.subplots(1,2,figsize=(6.6,2.3),constrained_layout=True,sharey=True)
for k,m in enumerate(['EfficientNetB0','CustomCNN']):
    d=pd.read_csv(R/'runs'/m/'analysis_per_image.csv'); d=d[(d.split=='ood')&d.valid_cam]
    pos=0; ticks=[]; labs=[]
    for lab,ln in [(0,'FFHQ-labeled'),(1,'SD-labeled')]:
        for cor,cn in [(1,'correct'),(0,'error')]:
            v=d[(d.label==lab)&(d.correct==cor)].drift.to_numpy()
            if len(v):
                bp=ax[k].boxplot(v,positions=[pos],widths=.55,showfliers=False,patch_artist=True,medianprops=dict(color=INK,lw=1),whiskerprops=dict(color=INK2,lw=.6),capprops=dict(color=INK2,lw=.6))
                bp['boxes'][0].set(facecolor=C[m] if cor==0 else 'white',edgecolor=C[m],lw=1)
                ax[k].scatter(pos+np.random.default_rng(2).uniform(-.2,.2,len(v)),v,s=2,color=INK2,alpha=.25,linewidths=0)
            ticks.append(pos); labs.append(f'{ln.split("-")[0]}\n{cn}\nn = {len(v)}'); pos+=1
        pos+=.5
    ax[k].set_xticks(ticks); ax[k].set_xticklabels(labs,fontsize=6.3); ax[k].set_title(NAME[m]+' (target, nonempty maps)',fontsize=8,color=INK)
    ax[k].grid(axis='y',color='#e6e6e6',lw=.5); ax[k].set_axisbelow(True)
ax[0].set_ylabel('Centroid drift')
fig.savefig(O/'fig3_drift_by_class.pdf'); fig.savefig(O/'fig3_drift_by_class.png'); plt.close(fig)
# Fig 4: class-pool decomposition of ROC-AUC
fig,ax=plt.subplots(1,2,figsize=(5.2,2.2),constrained_layout=True)
div=LinearSegmentedColormap.from_list('div',['#e76624','#f5f5f5','#1757ac'])
for k,m in enumerate(['CustomCNN','EfficientNetB0']):
    f=S[m]['source_factor_auc']; g=np.array([[f['real_test_fake_test'],f['real_test_fake_ood']],[f['real_ood_fake_test'],f['real_ood_fake_ood']]])
    ax[k].imshow(g,cmap=div,vmin=.2,vmax=.8)
    for a in range(2):
        for b in range(2): ax[k].text(b,a,f'{g[a,b]:.3f}',ha='center',va='center',fontsize=9,color=INK)
    ax[k].set_xticks([0,1]); ax[k].set_xticklabels(['Source\nmanipulated','Target\nSD-labeled']); ax[k].set_yticks([0,1]); ax[k].set_yticklabels(['Source real','Target\nFFHQ-labeled'] if k==0 else ['',''])
    ax[k].set_xlabel('Positive (fake) pool'); ax[k].set_title(NAME[m],fontsize=8,color=INK)
    for sp in ax[k].spines.values(): sp.set_visible(False)
    ax[k].tick_params(length=0)
ax[0].set_ylabel('Negative (real) pool')
fig.savefig(O/'fig4_pool_decomposition.pdf'); fig.savefig(O/'fig4_pool_decomposition.png'); plt.close(fig)
print('figures written to',O)
