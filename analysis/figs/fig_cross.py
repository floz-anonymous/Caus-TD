#!/usr/bin/env python3
"""Fig. 9: the other train -> test combinations: AUC of all 18 methods, sorted by the mean over the three settings.
Gen -> US and US -> Gen: cross-dataset protocol (three seeds, shared clusters removed; Table S8).
Gen -> OvUS: within-dataset runs on PCOSGen tested on OvUS-301 (15 runs; Table S5).

    python analysis/figs/fig_cross.py
"""
import pandas as pd

from _common import COLOR, FAMILY, METHODS, args, load_runs, nice, plt, save

a = args(__doc__)
R = load_runs(a.runs)
R = R[(R.tag == '') & R.method.isin(METHODS)]
cols = {
    'Gen → US': R[(R.protocol == 'cross') & (R.dataset == 'PCOSGen')].groupby('method').test_auc.mean(),
    'US → Gen': R[(R.protocol == 'cross') & (R.dataset == 'PCOS-US')].groupby('method').test_auc.mean(),
    'Gen → OvUS': R[(R.protocol == 'within') & (R.dataset == 'PCOSGen')].groupby('method').external_auc.mean(),
}
T = pd.DataFrame(cols) * 100
T = T.assign(mean=T.mean(axis=1)).sort_values('mean')
print(T.round(1).rename(index=nice).to_string())

fig, ax = plt.subplots(figsize=(5, 5.4))
mk = {'Gen → US': 'o', 'US → Gen': 's', 'Gen → OvUS': '^'}
for i, (m, r) in enumerate(T.iterrows()):
    c = COLOR[FAMILY[m]]
    ax.plot([r[k] for k in mk], [i] * 3, '-', c=c, lw=0.8, alpha=0.6)
    for k, s in mk.items():
        ax.plot(r[k], i, s, c=c, ms=5, label=k if i == 0 else None, mfc='white' if k == 'US → Gen' else c)
ax.set_yticks(range(len(T)))
ax.set_yticklabels([nice(m) for m in T.index], fontsize=8)
ax.set_xlabel('AUC (%)')
ax.legend(fontsize=7, loc='lower right')
save(fig, a.out, 'fig9_cross')
