#!/usr/bin/env python3
"""Fig. 1: acquisition shortcut in PCOS-US and its effect on evaluation.
(a)-(c) class-wise distributions of file size, mean brightness and black-border fraction (results/acquisition_stats.csv,
written by analysis/acquisition_stats.py); (d) in-domain vs. external balanced accuracy of the 18 methods trained on
PCOS-US and on PCOSGen (results/all_runs.csv), with Spearman rho.

    python analysis/figs/fig_shortcut.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import RESULTS, args, load_runs, main_runs, plt, save

a = args(__doc__, lambda ap: ap.add_argument('--stats', default=os.path.join(RESULTS, 'acquisition_stats.csv')))
fig, ax = plt.subplots(1, 4, figsize=(13, 2.8))
if os.path.exists(a.stats):
    S = pd.read_csv(a.stats)
    S = S[S.dataset == 'PCOS-US']
    for k, (col, lab, bins) in enumerate((('file_kb', 'File size (KB)', np.linspace(0, 120, 31)),
                                          ('brightness', 'Mean brightness', np.linspace(20, 130, 31)),
                                          ('black_fraction', 'Black-border fraction', np.linspace(0, 0.5, 31)))):
        for y, name, c in ((0, 'PCOM−', '#4c72b0'), (1, 'PCOM+', '#c44e52')):
            v = S[S.label == y][col]
            ax[k].hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), alpha=0.6, color=c, label=name)
        ax[k].set_xlabel(lab)
        ax[k].set_title(f'({"abc"[k]})', fontsize=9, loc='left')
        g = S.groupby('label')[col]
        print(f'{lab}: PCOM+ median {g.median()[1]:.2f} mean {g.mean()[1]:.2f} | PCOM- median {g.median()[0]:.2f} '
              f'mean {g.mean()[0]:.2f}')
    ax[0].set_ylabel('Images per class (%)')
    ax[1].legend(fontsize=7)
else:
    for k in range(3):
        ax[k].text(0.5, 0.5, 'needs results/acquisition_stats.csv', ha='center', fontsize=7, transform=ax[k].transAxes)

R = main_runs(load_runs(a.runs))
for ds, c, lab in (('PCOSGen', '#1f77b4', 'PCOSGen (clean)'), ('PCOS-US', '#d62728', 'PCOS-US (shortcut)')):
    g = R[R.dataset == ds].groupby('method')[['test_bacc', 'external_bacc']].mean() * 100
    r = spearmanr(g.test_bacc.round(1), g.external_bacc.round(1))
    ours = g.index == 'caustd'
    ax[3].scatter(g.test_bacc[~ours], g.external_bacc[~ours], s=14, c=c,
                  label=f'{lab}, ρ = {r.statistic:+.2f}{"*" if r.pvalue < 0.05 else " n.s."}')
    ax[3].scatter(g.test_bacc[ours], g.external_bacc[ours], s=80, c=c, marker='*')
    print(f'{ds}: in-domain {g.test_bacc.min():.1f}-{g.test_bacc.max():.1f}, external {g.external_bacc.min():.1f}-'
          f'{g.external_bacc.max():.1f}, Spearman rho (means rounded to 0.1) {r.statistic:+.2f} p = {r.pvalue:.2f}')
ax[3].axhline(50, ls='--', c='k', lw=0.8)
ax[3].set_xlabel('In-domain bacc (%)')
ax[3].set_ylabel('External bacc (%)')
ax[3].set_title('(d)', fontsize=9, loc='left')
ax[3].legend(fontsize=6, loc='upper left')
save(fig, a.out, 'fig1_shortcut')
