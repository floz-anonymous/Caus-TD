#!/usr/bin/env python3
"""Fig. 5: duplicate audit.
(a) eight files of one duplicate cluster that spans both development datasets (needs the images: pass --manifest,
    the manifest.csv written by scripts/01_build_manifest.py);
(b) number of images and of independent clusters per dataset (results/audit.txt).

    python analysis/figs/fig_audit.py [--manifest $CAUSTD_OUT/manifest.csv]
"""
import os
import re

import pandas as pd

from _common import RESULTS, args, plt, save


def extra(ap):
    ap.add_argument('--audit', default=os.path.join(RESULTS, 'audit.txt'))
    ap.add_argument('--manifest', default=None)


a = args(__doc__, extra)
txt = open(a.audit).read().split('=== FINAL COUNTS')[1]
counts = {m.group(1): (int(m.group(2)), int(m.group(3)))
          for m in re.finditer(r'^(\S+): images (\d+) .*?unique clusters (\d+)', txt, re.M)}
order = [d for d in ('PCOS-US', 'PCOSGen', 'OvUS-301') if d in counts]
for d in order:
    print(f'{d}: {counts[d][0]} images, {counts[d][1]} clusters')

fig = plt.figure(figsize=(10, 3))
axb = fig.add_axes([0.70, 0.15, 0.28, 0.75])
x = range(len(order))
axb.bar([i - 0.2 for i in x], [counts[d][0] for d in order], 0.4, label='images', color='#bbbbbb')
axb.bar([i + 0.2 for i in x], [counts[d][1] for d in order], 0.4, label='clusters', color='#4c72b0')
for i, d in enumerate(order):
    axb.text(i - 0.2, counts[d][0] + 30, f'{counts[d][0]:,}', ha='center', fontsize=7)
    axb.text(i + 0.2, counts[d][1] + 30, f'{counts[d][1]:,}', ha='center', fontsize=7)
axb.set_xticks(list(x))
axb.set_xticklabels(order, fontsize=8)
axb.legend(fontsize=7)
axb.set_title('(b) Images vs. clusters', fontsize=9)

if a.manifest and os.path.exists(a.manifest):
    from PIL import Image
    m = pd.read_csv(a.manifest)
    dev = m[~m.external_only.astype(bool)]
    span = dev.groupby('global_cluster').dataset.nunique()
    gc = dev[dev.global_cluster.isin(span[span > 1].index)].groupby('global_cluster').size().idxmax()
    files = m[m.global_cluster == gc].sort_values('dataset').head(8)
    for k, (p, ds) in enumerate(zip(files.path, files.dataset)):
        ax = fig.add_axes([0.01 + (k % 4) * 0.16, 0.52 - (k // 4) * 0.45, 0.15, 0.42])
        ax.imshow(Image.open(p).convert('L'), cmap='gray')
        ax.set_axis_off()
        ax.set_title(ds, fontsize=6)
    print(f'(a) cluster {gc}: {len(m[m.global_cluster == gc])} files')
else:
    fig.text(0.3, 0.5, '(a) needs --manifest (images)', ha='center', fontsize=8)
save(fig, a.out, 'fig5_audit')
