#!/usr/bin/env python3
"""Stage 6: collect every finished run into one table, then compute the tables and the statistics.

    python scripts/06_aggregate.py --config configs/data.yaml

Writes to <out_dir>/results/:
  all_runs.csv     one row per run (<out_dir>/runs/*/result.json): every cluster-weighted and image-level metric,
                   perturbation accuracies and flip rates, label-probe AUCs (same columns as results/all_runs.csv)
  tables.md        analysis/tables.py: means +/- std, Wilcoxon signed-rank over paired (fold, seed) runs with Holm
                   correction within each dataset and evaluation set
  ci_runlevel.md   analysis/paired_ci.py: run-level paired cluster-bootstrap 95 % intervals of the bacc difference
                   (B = 2,000), computed from the per-image predictions of each run
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
import pandas as pd

from caustd.utils import load_cfg, out_dir

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--B', type=int, default=2000, help='bootstrap resamples')
a = ap.parse_args()
cfg = load_cfg(a.config)
OUT = os.path.expandvars(os.path.expanduser(cfg['out_dir']))
rd = out_dir(cfg, 'results')

rows = []
for f in sorted(glob.glob(os.path.join(OUT, 'runs', '*', 'result.json'))):
    r = json.load(open(f))
    base = dict(run=r['run'], method=r['method'], tag=r['tag'], dataset=r['dataset'], fold=r['fold'],
                seed=r['seed'], protocol=r['protocol'], best_iter=r['best_iter'], minutes=r['train_minutes'],
                n_syn=r['n'].get('synthetic', 0))
    for role in ('test', 'external', 'test_img', 'external_img'):   # *_img = image-level (secondary)
        for k, v in (r.get(role) or {}).items():
            base[f'{role}_{k}'] = v
    for name, m in (r.get('perturb') or {}).items():
        base[f'pert_{name}_acc'] = m['acc']; base[f'pert_{name}_flip'] = m['flip_rate']
    for k, v in (r.get('probe') or {}).items():
        base[f'probe_{k}'] = v
    rows.append(base)
if not rows:
    sys.exit('no results yet')
runs_csv = os.path.join(rd, 'all_runs.csv')
pd.DataFrame(rows).to_csv(runs_csv, index=False)
print(f'{len(rows)} runs -> {runs_csv}')

py = sys.executable
subprocess.run([py, os.path.join(ROOT, 'analysis', 'tables.py'), '--runs', runs_csv, '--extra', '',
                '--out', os.path.join(rd, 'tables.md')], check=True)
subprocess.run([py, os.path.join(ROOT, 'analysis', 'paired_ci.py'), '--runs', os.path.join(OUT, 'runs'),
                '--B', str(a.B), '--out', os.path.join(rd, 'ci_runlevel.md')], check=True)
