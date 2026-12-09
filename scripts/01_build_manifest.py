#!/usr/bin/env python3
"""Stage 1: load all datasets, hash images, audit duplicates, assign cluster-level folds, cache images.
Writes <out_dir>/manifest.csv, <out_dir>/audit.txt, <out_dir>/image_cache.npz"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from caustd import data as D
from caustd.utils import load_cfg, out_dir

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
a = ap.parse_args()
cfg = load_cfg(a.config)
od = out_dir(cfg)

df = D.load_all(cfg)
print(f'\nloaded {len(df)} images')
print(df.groupby(['dataset', 'label']).size().unstack(fill_value=0))
print('hashing ...')
df['md5'] = [D.md5(p) for p in df.path]
df['phash'] = [D.phash64(p) for p in df.path]
pairs = D.close_pairs(df.phash.tolist(), 14)

report = D.audit_report(df, pairs)
tau = cfg['dedup']['tau']
df['global_cluster'] = D.union_find_clusters(len(df), pairs, tau, df.md5.tolist())
df['cluster'] = df['global_cluster']
conf = df.groupby('cluster').label.nunique()
n_conf = int((conf > 1).sum())
# clusters with conflicting labels are ambiguous duplicates: drop them entirely
drop = df.cluster.isin(conf[conf > 1].index)
df = df[~drop].reset_index(drop=True)
df = D.assign_folds(df, cfg)
df['phash'] = df.phash.map(lambda v: f'{v:016x}')
df.to_csv(os.path.join(od, 'manifest.csv'), index=False)

summary = ['=== AUDIT (pHash 64-bit; clusters via union-find incl. exact md5 copies) ===', report, '',
           f'Chosen tau = {tau}. Clusters with conflicting labels dropped: {n_conf} ({int(drop.sum())} images).', '',
           '=== FINAL COUNTS (after dropping conflicts) ===']
for ds, sub in df.groupby('dataset'):
    summary.append(f'{ds}: images {len(sub)} (+{(sub.label==1).sum()} / -{(sub.label==0).sum()}), '
                   f'unique clusters {sub.cluster.nunique()} '
                   f'(+{sub[sub.label==1].cluster.nunique()} / -{sub[sub.label==0].cluster.nunique()})')
    if (sub.fold >= 0).any():
        summary.append('   per fold (images +/-): ' + ', '.join(
            f'{k}:{(f.label==1).sum()}/{(f.label==0).sum()}' for k, f in sub.groupby('fold')))
txt = '\n'.join(summary)
print('\n' + txt)
open(os.path.join(od, 'audit.txt'), 'w').write(txt + '\n')

print('caching images ...')
D.ImageCache(df.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
print(f'done -> {od}')
