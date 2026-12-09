#!/usr/bin/env python3
"""Fig. 6: external AUC on OvUS-301 of the 18 methods trained on PCOS-US (mean +/- std over 15 runs), sorted.
Filled markers: AUC significantly lower than Caus-TD (Holm-corrected Wilcoxon p < 0.05, same family as Table II).

    python analysis/figs/fig_external.py [--dataset PCOS-US]
"""
from _common import COLOR, FAMILY, args, load_runs, main_runs, nice, plt, save, pct
from tables import paired_tests

a = args(__doc__, lambda ap: ap.add_argument('--dataset', default='PCOS-US'))
R = load_runs(a.runs)
W = R[(R.protocol == 'within') & (R.dataset == a.dataset) & ((R.tag == '') | (R.name == 'sup_full'))]
p = paired_tests(W, 'external', 'auc')
M = main_runs(R)
M = M[M.dataset == a.dataset]
g = M.groupby('method').external_auc.agg(['mean', 'std']).sort_values('mean')
g['std'] = M.groupby('method').external_auc.std(ddof=0)

fig, ax = plt.subplots(figsize=(4.2, 5.2))
for i, (m, r) in enumerate(g.iterrows()):
    c = COLOR[FAMILY[m]]
    sig = m != 'caustd' and p.get(m, 1) < 0.05 and r['mean'] < g.loc['caustd', 'mean']
    ax.errorbar(r['mean'] * 100, i, xerr=r['std'] * 100, fmt='o', color=c, mfc=c if sig else 'white', ms=6, capsize=2)
    ax.text(r['mean'] * 100 + r['std'] * 100 + 0.6, i, f"{r['mean'] * 100:.1f}", va='center', fontsize=7)
    print(f"{nice(m):18s} {r['mean'] * 100:5.1f} ± {r['std'] * 100:4.1f}  Holm p = {p.get(m, float('nan')):.3g}"
          f"{'  (filled)' if sig else ''}")
ax.set_yticks(range(len(g)))
ax.set_yticklabels([nice(m) for m in g.index], fontsize=8)
ax.axvline(50, ls='--', c='k', lw=0.8)
ax.set_xlabel('External AUC on OvUS-301 (%)')
ax.set_title(f'Trained on {a.dataset}', fontsize=9)
save(fig, a.out, 'fig6_external')
