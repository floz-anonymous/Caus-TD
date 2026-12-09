#!/usr/bin/env python3
"""Fig. 7: linear-probe AUC for two acquisition attributes (within-class median split of brightness and of the
black-border fraction; seed 0, five folds; image level). Lower = less acquisition information in the feature.

Reads results/extra_tests_runs.csv: the seed-0 re-runs of scripts/04_train_cats.py with --extra-tests.

    python analysis/figs/fig_probes.py
"""
import os

import numpy as np

from _common import RESULTS, args, load_runs, plt, save

a = args(__doc__, lambda ap: ap.add_argument('--extra', default=os.path.join(RESULTS, 'extra_tests_runs.csv')))
X = load_runs(a.extra)
BARS = [('sup', 'f_cau', 'Supervised'), ('mt', 'f_cau', 'Mean Teacher'), ('fixmatch', 'f_cau', 'FixMatch'),
        ('caustd_nocausal', 'f_cau', 'w/o causal\nmodule'), ('caustd_noisebank', 'f_cau', 'Noise ctrl.\nF_cau'),
        ('caustd', 'f_cau', 'Caus-TD\nF_cau'), ('caustd', 'f_con', 'Caus-TD\nF_con')]
ATTR = [('brightness', 'Brightness', '#4c72b0'), ('black_fraction', 'Black-border fraction', '#dd8452')]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, ds, lo in zip(axes, ('PCOS-US', 'PCOSGen'), (80, 60)):
    x = np.arange(len(BARS))
    for k, (attr, label, col) in enumerate(ATTR):
        vals, errs = [], []
        for name, feat, _ in BARS:
            v = X[(X.dataset == ds) & (X.name == name)][f'acq_{attr}_{feat}_auc'] * 100
            vals.append(v.mean()); errs.append(v.std(ddof=0))
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, yerr=errs, color=col, label=label, capsize=2)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.38, v + 1.2, f'{v:.1f}', ha='center', fontsize=6, rotation=90)
        print(ds, label, ' '.join(f'{b[2].replace(chr(10), " ")}={v:.1f}' for b, v in zip(BARS, vals)))
    ax.set_xticks(x)
    ax.set_xticklabels([b[2] for b in BARS], fontsize=7)
    ax.set_ylim(lo, 100)
    ax.set_ylabel('Probe AUC (%)')
    ax.set_title(f'({"ab"[ds == "PCOSGen"]}) {ds}', fontsize=9)
axes[1].legend(fontsize=7, loc='upper left')
save(fig, a.out, 'fig7_probes')
