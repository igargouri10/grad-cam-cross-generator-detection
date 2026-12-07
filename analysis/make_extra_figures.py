"""Figures for the December 2026 post-hoc analyses (aggregate data only; no face images).

Usage (from the repository root):  python analysis/make_extra_figures.py [figure_out_dir]
Default output directory: figures/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'analysis' / 'results'
O = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'figures'
O.mkdir(parents=True, exist_ok=True)
C = {'CustomCNN': '#257de0', 'EfficientNetB0': '#f47230'}
NAME = {'CustomCNN': 'CustomCNN', 'EfficientNetB0': 'EfficientNet-B0'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'savefig.dpi': 300, 'pdf.fonttype': 42})
R = json.loads((RES / 'extra_analyses.json').read_text())

# Figure 5: standardized paired effects (d_z) for all 18 spatial tests
METRICS = [('iou_0.3', 'IoU, threshold 0.3'), ('iou_0.5', 'IoU, threshold 0.5'), ('iou_0.7', 'IoU, threshold 0.7'),
           ('centroid', 'Centroid distance'), ('topk_iou_5', 'Top-5% IoU'), ('topk_iou_10', 'Top-10% IoU'),
           ('topk_iou_20', 'Top-20% IoU'), ('spearman_map', 'Map rank correlation'), ('emd_7x7', "Earth mover's distance")]
DIST = {'centroid', 'emd_7x7'}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True, sharey=True)
for k, m in enumerate(['CustomCNN', 'EfficientNetB0']):
    rows = R[m]['spatial_alt_metrics_seed0']
    mde = R[m]['power']['iou_0.5']['mde_dz_alpha_holm_step1_of_18']
    ax[k].axvspan(-mde, mde, color='#f3f3f3', lw=0, zorder=0)
    ax[k].axvline(0, color=INK2, lw=.6, ls=(0, (3, 2)))
    for i, (key, lab) in enumerate(METRICS):
        r = rows[key]
        # orient so that negative always means less agreement across datasets
        s = -1 if key in DIST else 1
        dz, lo, hi = s * r['cohen_dz'], *(sorted(s * x for x in r['dz_ci']))
        y = len(METRICS) - 1 - i
        sig = r['holm_p_all18'] < 0.05
        ax[k].plot([lo, hi], [y, y], color=C[m], lw=1.4, solid_capstyle='round')
        ax[k].scatter([dz], [y], s=30, marker='o', facecolor=C[m] if sig else 'white', edgecolor=C[m], lw=1.2, zorder=3)
        if sig:
            ax[k].text(hi + .04, y, f"Holm p = {r['holm_p_all18']:.3f}", va='center', fontsize=6.3, color=INK)
    ax[k].axhline(len(METRICS) - 4.5, color=GRID, lw=.6)
    ax[k].set_yticks(range(len(METRICS)))
    ax[k].set_yticklabels([lab for _, lab in METRICS][::-1])
    ax[k].set_title(f"{NAME[m]} (n = {rows['iou_0.5']['n']} triplets)", fontsize=8, color=INK)
    ax[k].set_xlabel('Standardized paired effect $d_z$\n(negative = less agreement across datasets)')
    ax[k].set_xlim(-.95, .95)
    ax[k].grid(axis='x', color=GRID, lw=.5)
    ax[k].set_axisbelow(True)
fig.savefig(O / 'fig5_spatial_effects.pdf')
fig.savefig(O / 'fig5_spatial_effects.png')
plt.close(fig)

# Figure 6: reliability diagrams, source test vs target
rel = pd.read_csv(RES / 'reliability_bins.csv')
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1), constrained_layout=True, sharey=True)
for k, m in enumerate(['CustomCNN', 'EfficientNetB0']):
    ax[k].plot([0, 1], [0, 1], color=INK2, lw=.6, ls=(0, (3, 2)))
    for split, lab, face, ls in [('test', 'Source test', 'white', (0, (1, 1))), ('ood', 'Target', C[m], '-')]:
        d = rel[(rel.model == m) & (rel.split == split)]
        cal = R[m]['calibration'][split]
        ax[k].plot(d.mean_prob, d.frac_fake, color=C[m], lw=1.2, ls=ls, zorder=2)
        ax[k].scatter(d.mean_prob, d.frac_fake, s=8 + 60 * d.n / d.n.max(), facecolor=face, edgecolor=C[m], lw=1, zorder=3,
                      label=f"{lab}: ECE {cal['ece15']:.3f}, Brier {cal['brier']:.3f}")
    ax[k].set_xlim(0, 1)
    ax[k].set_ylim(-.02, 1.02)
    ax[k].set_xlabel('Mean predicted fake probability (bin)')
    ax[k].set_title(NAME[m], fontsize=8, color=INK)
    ax[k].legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1, handletextpad=.3)
    ax[k].grid(color=GRID, lw=.5)
    ax[k].set_axisbelow(True)
ax[0].set_ylabel('Observed fraction fake')
fig.savefig(O / 'fig6_reliability.pdf')
fig.savefig(O / 'fig6_reliability.png')
plt.close(fig)
print('wrote', O)
