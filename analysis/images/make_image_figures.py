"""Figures for the image-based post-hoc experiments (aggregate statistics only; no image, no
per-image map). Reads analysis/results/images/*.json and writes vector PDFs.

Usage (from the repository root): python analysis/images/make_image_figures.py [figure_out_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / 'analysis/results/images'
O = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'figures'
O.mkdir(parents=True, exist_ok=True)
C = {'CustomCNN': '#257de0', 'EfficientNetB0': '#f47230'}
NAME = {'CustomCNN': 'CustomCNN', 'EfficientNetB0': 'EfficientNet-B0'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'savefig.dpi': 300, 'pdf.fonttype': 42})
MODELS = ['CustomCNN', 'EfficientNetB0']

# ---------------------------------------------------------------- Figure 7: sanity + faithfulness
A = json.loads((RES / 'exp_a_sanity.json').read_text())
B = json.loads((RES / 'exp_b_faithfulness.json').read_text())
fig, ax = plt.subplots(1, 3, figsize=(7.0, 3.0), constrained_layout=True, gridspec_kw={'width_ratios': [0.75, 1.25, 1.35]})
for k, m in enumerate(MODELS):
    a = ax[k]
    for mode, ls, mk in [('cascading', '-', 'o'), ('independent', (0, (3, 2)), 's')]:
        rows = A[m][mode]
        x = np.arange(len(rows) + 1)
        med = [1.0] + [r['spearman']['median'] for r in rows]
        lo = [1.0] + [r['spearman']['q25'] for r in rows]
        hi = [1.0] + [r['spearman']['q75'] for r in rows]
        a.fill_between(x, lo, hi, color=C[m], alpha=.15 if mode == 'cascading' else .07, lw=0)
        a.plot(x, med, ls=ls, marker=mk, ms=3.5, lw=1.4 if mode == 'cascading' else 1, color=C[m],
               mfc=C[m] if mode == 'cascading' else 'white', label=mode)
    ref = A[m]['between_image_reference']['spearman']['median']
    a.axhline(ref, color=INK2, lw=.6, ls=':')
    a.text(.6, ref + .02, 'two different images', ha='left', va='bottom', fontsize=6, color=INK2)
    a.axhline(0, color=GRID, lw=.6, zorder=0)
    a.set_xticks(np.arange(len(rows) + 1))
    a.set_xticklabels(['none'] + [r['block'].replace('dense_out', 'dense').replace('dense_head', 'dense').replace('_', ' ') for r in rows],
                      rotation=60, ha='right', fontsize=6.5)
    a.set_ylim(-.3, 1.05)
    a.set_title(f'({"ab"[k]}) {NAME[m]}', fontsize=8, loc='left', color=INK)
    a.set_xlabel('re-initialized block (output first)', fontsize=7)
    if k == 0:
        a.set_ylabel('Spearman, original vs randomized map\n(median and IQR over 400 images)')
    a.legend(frameon=False, fontsize=6.5, loc='upper right')
# (c) faithfulness gains vs random map
a = ax[2]
MEAS = [('deletion', 'Deletion'), ('insertion', 'Insertion'), ('morf', 'ROAD MoRF'), ('lerf', 'ROAD LeRF')]
SUB = [('source_real', 'src real'), ('source_fake', 'src fake'), ('target_FFHQ', 'FFHQ'), ('target_SD', 'SD')]
yt, yl = [], []
y = 0
for i, (mk, ml) in enumerate(MEAS):
    for j, (sk, sl) in enumerate(SUB):
        for k, m in enumerate(MODELS):
            r = B[m]['gain_vs_random'][sk][mk]
            yy = y + (k - .5) * .32
            filled = r['holm_p_32'] < .05
            a.plot(r['ci'], [yy, yy], color=C[m], lw=1)
            a.plot(r['mean_gain'], yy, 'o', ms=3.2, color=C[m], mfc=C[m] if filled else 'white', mew=.9)
        yt.append(y); yl.append(f'{ml}, {sl}')
        y += 1
    y += .6
a.axvline(0, color=INK2, lw=.6, ls=(0, (3, 2)))
a.set_yticks(yt); a.set_yticklabels(yl, fontsize=6); a.invert_yaxis()
a.set_xlabel('Gain over a random map in fake probability\n(> 0: Grad-CAM more faithful)', fontsize=7)
a.set_title('(c) Removal tests (mean, 95% CI)', fontsize=8, loc='left', color=INK)
for m in MODELS:
    a.plot([], [], 'o', color=C[m], ms=3.5, label=NAME[m])
a.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.savefig(O / 'fig7_sanity_faithfulness.pdf'); fig.savefig(O / 'fig7_sanity_faithfulness.png')
plt.close(fig)

# ---------------------------------------------------------------- Figure 8: method and layer robustness
if (RES / 'exp_cd_methods.json').exists():
    D = json.loads((RES / 'exp_cd_methods.json').read_text())
    METH = [('gradcam', 'Grad-CAM (paper)'), ('gradcampp', 'Grad-CAM++'), ('layercam', 'LayerCAM'), ('scorecam', 'Score-CAM'),
            ('ig', 'Integrated Gradients'), ('gradcam_block5c_add', 'Grad-CAM, 14×14 block'), ('layercam_block5c_add', 'LayerCAM, 14×14 block'),
            ('gradcam_block3b_add', 'Grad-CAM, 28×28 block'), ('layercam_block3b_add', 'LayerCAM, 28×28 block')]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True, sharey=True)
    m = 'EfficientNetB0'
    rows = [(k, l) for k, l in METH if k in D[m]]
    for i, (key, lab) in enumerate(rows):
        s = D[m][key]['spatial18']
        for off, meas, mk in [(-.15, 'spearman_map', 'o'), (.15, 'emd_7x7', 'D')]:
            r = s[meas]
            sgn = -1 if meas == 'emd_7x7' else 1
            lo, hi = sorted([sgn * r['dz_ci'][0], sgn * r['dz_ci'][1]])
            ax[0].plot([lo, hi], [i + off] * 2, color=C[m], lw=1)
            ax[0].plot(r['dz_agreement'], i + off, mk, ms=3.4, color=C[m], mfc=C[m] if r.get('holm_p_18', 1) < .05 else 'white', mew=.9)
        de = D[m][key]['drift_error']['0.5']
        for off, lab_, mk in [(-.15, '0', 'o'), (.15, '1', 's')]:
            r = de[lab_]
            if r['rho'] is None:
                continue
            ax[1].plot(r['ci'], [i + off] * 2, color=INK2, lw=1)
            ax[1].plot(r['rho'], i + off, mk, ms=3.4, color=INK if lab_ == '1' else 'white', mec=INK, mew=.9)
    ax[0].axvline(0, color=INK2, lw=.6, ls=(0, (3, 2))); ax[1].axvline(0, color=INK2, lw=.6, ls=(0, (3, 2)))
    ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([l for _, l in rows], fontsize=7); ax[0].invert_yaxis()
    ax[0].set_xlabel('$d_z$ (< 0: less agreement across datasets)')
    ax[0].set_title('(a) EfficientNet-B0 whole-map agreement', fontsize=8, loc='left', color=INK)
    ax[0].plot([], [], 'o', color=C[m], ms=3.4, label='map rank correlation'); ax[0].plot([], [], 'D', color=C[m], ms=3.4, label="earth mover's distance")
    ax[0].legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[1].set_xlabel('Spearman $\\rho$, drift vs error (target, threshold 0.5)')
    ax[1].set_title('(b) EfficientNet-B0 drift–error, by true label', fontsize=8, loc='left', color=INK)
    ax[1].plot([], [], 'o', color='white', mec=INK, ms=3.4, label='FFHQ-labeled'); ax[1].plot([], [], 's', color=INK, ms=3.4, label='SD-labeled')
    ax[1].legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(O / 'fig8_method_robustness.pdf'); fig.savefig(O / 'fig8_method_robustness.png')
    print('figures written to', O)
