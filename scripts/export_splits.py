#!/usr/bin/env python3
"""Export the split manifests: the cluster of every image and the role of every image in every run.

    python scripts/export_splits.py --config configs/data.yaml [--out results/splits]

Writes (paths relative to the data root of configs/data.yaml):
  clusters.csv                         every audited image: dataset, label, MD5, pHash, global cluster (all datasets
                                       jointly), within-dataset cluster, test fold (-1 = external only)
  <dataset>_fold<k>_seed<s>.csv        within-dataset run: role of each image (labeled / unlabeled / val / test /
                                       external) for test fold k and run seed s
  <dataset>_cross_seed<s>.csv          cross-dataset run trained on <dataset>: test = the other development dataset
                                       without the clusters it shares with <dataset>
The test fold depends only on the audit; the validation and labeled subsets also depend on the run seed. The roles
are produced by caustd.data.split_for_fold, the function every training script calls, so they are the splits of
the runs in results/all_runs.csv.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pandas as pd

from caustd import data as D
from caustd.utils import load_cfg

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--out', default='results/splits')
ap.add_argument('--seeds', default='0,1,2')
a = ap.parse_args()
cfg = load_cfg(a.config)
OUT = os.path.expandvars(os.path.expanduser(cfg['out_dir']))
root = os.path.abspath(os.path.expandvars(os.path.expanduser(cfg['root'])))
os.makedirs(a.out, exist_ok=True)
man = pd.read_csv(os.path.join(OUT, 'manifest.csv'))
man['external_only'] = man.external_only.astype(str).str.lower().eq('true')
rel = lambda s: s.map(lambda p: os.path.relpath(os.path.abspath(p), root))

C = man[['path', 'dataset', 'label', 'md5', 'phash', 'global_cluster', 'cluster', 'fold']].copy()
C['path'] = rel(C.path)
C.to_csv(os.path.join(a.out, 'clusters.csv'), index=False)

seeds = [int(s) for s in a.seeds.split(',')]
dev = sorted(man[~man.external_only].dataset.unique())
n = 0
for ds in dev:
    jobs = [('within', k, s) for k in range(cfg['folds']) for s in seeds] + [('cross', -1, s) for s in seeds]
    for proto, k, s in jobs:
        sp = D.split_for_fold(man, ds, k, cfg, seed=s, protocol=proto)
        parts = []
        for role in ('labeled', 'unlabeled', 'val', 'test', 'external'):
            p = sp[role][['path', 'dataset', 'label', 'cluster', 'global_cluster']].copy()
            p['role'] = role
            parts.append(p)
        T = pd.concat(parts)
        T['path'] = rel(T.path)
        name = f'{ds}_fold{k}_seed{s}.csv' if proto == 'within' else f'{ds}_cross_seed{s}.csv'
        T.to_csv(os.path.join(a.out, name), index=False)
        n += 1
        print(name, T.role.value_counts().reindex(['labeled', 'unlabeled', 'val', 'test', 'external']).to_dict())
shared = man[~man.external_only].groupby('global_cluster').dataset.nunique()
print(f'\n{n} split files + clusters.csv in {a.out}; clusters shared between development datasets: '
      f'{int((shared > 1).sum())} ({int(man[man.global_cluster.isin(shared[shared > 1].index)].shape[0])} images)')
