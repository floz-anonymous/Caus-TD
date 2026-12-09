#!/usr/bin/env python3
"""Fig. 8: ablation of Caus-TD, trained on PCOS-US and tested on OvUS-301 (seed 0, mean over five folds; error bars:
one standard deviation). The dashed line marks the full model. Numbers = external columns of Table S9.

    python analysis/figs/fig_ablation.py
"""
from _common import args, load_runs, plt, save

VARIANTS = [('', 'Full Caus-TD'), ('nocausal', 'w/o causal module'), ('nocon', 'w/o con'), ('nob', 'w/o b'),
            ('stratbank', 'label-cond. bank'), ('noisebank', 'Gaussian noise ctrl.'), ('nocr', 'w/o CR'),
            ('nosyn', 'w/o ADiS images'), ('unfiltered', 'unfiltered ADiS')]
COL = ['#d62728'] + ['#2ca02c'] * 5 + ['#1f77b4'] * 3          # full model / causal / semi-supervised components

a = args(__doc__)
R = load_runs(a.runs)
A = R[(R.protocol == 'within') & (R.method == 'caustd') & (R.seed == 0) & (R.dataset == 'PCOS-US')]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, (col, label) in zip(axes, (('external_bacc', 'External bacc (%)'), ('external_auc', 'External AUC (%)'))):
    m = [A[A.tag == t][col].mean() * 100 for t, _ in VARIANTS]
    s = [A[A.tag == t][col].std(ddof=0) * 100 for t, _ in VARIANTS]
    y = range(len(VARIANTS))[::-1]
    ax.barh(list(y), m, xerr=s, color=COL, capsize=2)
    ax.axvline(m[0], ls='--', c='k', lw=0.8)
    for yi, v in zip(y, m):
        ax.text(v + 0.2, yi + 0.3, f'{v:.1f}', fontsize=7)
    ax.set_xlim(45 if 'bacc' in col else 45, None)
    ax.set_xlabel(label)
    print(label, ' | '.join(f'{n}: {v:.1f} ± {e:.1f}' for (_, n), v, e in zip(VARIANTS, m, s)))
axes[0].set_yticks(range(len(VARIANTS))[::-1])
axes[0].set_yticklabels([n for _, n in VARIANTS], fontsize=8)
save(fig, a.out, 'fig8_ablation')
