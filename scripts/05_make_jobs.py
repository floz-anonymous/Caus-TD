#!/usr/bin/env python3
"""Write the main experiment grid to runs/jobs_all.txt (one job per line: REQUIRED_FILE<TAB>COMMAND).
A job starts only once REQUIRED_FILE exists ('-' = no requirement); runs that finished are skipped
by the training scripts themselves, so the list can be re-run safely after an interruption."""
import argparse, os

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--datasets', nargs='+', default=['PCOS-US', 'PCOSGen'])
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--sens-dataset', default='PCOSGen')
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--extra', default='', help='extra args for every training job (e.g. --iters 50 for tests)')
ap.add_argument('--adis-extra', default='')
ap.add_argument('--out', default='runs/jobs_all.txt')
a = ap.parse_args()

import yaml
cfg = yaml.safe_load(open(a.config))
OUT = os.path.expandvars(os.path.expanduser(cfg['out_dir']))
C = f'--config {a.config} --workers {a.workers}'
jobs = []


def adis_done(ds, fold_name):
    return os.path.join(OUT, 'adis', f'{ds}__{fold_name}', 'kept.csv')


def train(method, ds, fold, seed, tag='', flags='', protocol='within'):
    fold_name = f'fold{fold}' if protocol == 'within' else 'cross'
    needs_syn = method == 'caustd' and '--no-syn' not in flags
    req = adis_done(ds, fold_name) if needs_syn else '-'
    t = f' --tag {tag}' if tag else ''
    jobs.append(f'{req}\tpython scripts/04_train_cats.py {C} --method {method} --dataset {ds} --fold {fold} '
                f'--seed {seed} --protocol {protocol}{t} {flags} {a.extra}'.strip())


# A. diffusion per fold (+ one per dataset for the cross-dataset protocol)
for ds in a.datasets:
    for k in range(a.folds):
        jobs.append(f'-\tpython scripts/02_adis.py {C} --dataset {ds} --fold {k} {a.adis_extra}'.strip())
    jobs.append(f'-\tpython scripts/02_adis.py {C} --dataset {ds} --protocol cross {a.adis_extra}'.strip())

# B. main comparison (+ fully supervised reference)
for ds in a.datasets:
    for k in range(a.folds):
        for s in a.seeds:
            for m in ('sup', 'mt', 'fixmatch', 'caustd'):
                train(m, ds, k, s)
        train('sup', ds, k, 0, tag='full', flags='--labeled-fraction 1.0')

# C. ablations (seed 0, all folds, both datasets)
ABL = {'nocausal': '--no-causal', 'nocon': '--lambda-con 0', 'nob': '--lambda-b 0', 'nocr': '--lambda-cr 0',
       'nosyn': '--no-syn', 'unfiltered': '--syn-set unfiltered', 'stratbank': '--bank-mode stratified',
       'noisebank': '--bank-mode noise'}   # non-causal residual regularizer control
for ds in a.datasets:
    for k in range(a.folds):
        for tag, fl in ABL.items():
            train('caustd', ds, k, 0, tag=tag, flags=fl)

# D. sensitivity of the loss weights (one dataset, seed 0)
for k in range(a.folds):
    for lam in ('con', 'b', 'cr'):
        for v in ('0.1', '0.5', '2.0'):
            train('caustd', a.sens_dataset, k, 0, tag=f'l{lam}{v}', flags=f'--lambda-{lam} {v}')

# E. cross-dataset generalisation (train on one dataset, test on the other + OvUS-301)
for ds in a.datasets:
    for s in a.seeds:
        for m in ('sup', 'mt', 'fixmatch', 'caustd'):
            train(m, ds, -1, s, protocol='cross')

os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
with open(a.out, 'w') as f:
    f.write('\n'.join(jobs) + '\n')
print(f'{len(jobs)} jobs -> {a.out}')
