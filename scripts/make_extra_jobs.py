#!/usr/bin/env python3
"""Job list for the runs that follow the main grid (format: see scripts/gpu_pool.py).

 A. Validation-selected Caus-TD (lambda_CR = 0.1, tag 'sel'): 5 folds x 3 seeds x 2 datasets + cross-dataset,
    written to the main output folder (rows 'caustd' / tag 'sel' of results/all_runs.csv).
 B. Extra tests (seed 0, 5 folds, both datasets): supervised, Mean Teacher, FixMatch, Caus-TD, Caus-TD without the
    causal module and the noise control, re-run with --extra-tests (acquisition harmonisation of the test images and
    acquisition probes: Supplementary Tables S17-S18, Fig. 7) and --save-model (t-SNE and attention maps). They go
    to a separate output folder (configs/data_extra.yaml, out_dir = ${CAUSTD_OUT}_extra) so that they do not replace
    the runs of the main grid; this script prepares that folder by reusing the manifest, the image cache and the
    ADiS outputs of the main folder. Their records are results/extra_tests_runs.csv.

    python scripts/make_extra_jobs.py [--config configs/data.yaml] [--extra-config configs/data_extra.yaml]
"""
import argparse
import os
import shutil

import yaml

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--extra-config', default='configs/data_extra.yaml')
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--out', default='runs/jobs_extra.txt')
a = ap.parse_args()
expand = lambda p: os.path.expandvars(os.path.expanduser(p))
OUT = expand(yaml.safe_load(open(a.config))['out_dir'])
XOUT = expand(yaml.safe_load(open(a.extra_config))['out_dir'])
J = []
kept = lambda ds, f: os.path.join(OUT, 'adis', f'{ds}__{f}', 'kept.csv')

# A. validation-selected setting
C = f'--config {a.config} --workers {a.workers} --lambda-cr 0.1 --tag sel --method caustd'
for ds in ('PCOS-US', 'PCOSGen'):
    for k in range(5):
        for s in (0, 1, 2):
            J.append(f'{kept(ds, f"fold{k}")}\tpython scripts/04_train_cats.py {C} --dataset {ds} --fold {k} --seed {s}')
    for s in (0, 1, 2):
        J.append(f'{kept(ds, "cross")}\tpython scripts/04_train_cats.py {C} --dataset {ds} --fold -1 --seed {s} '
                 f'--protocol cross')

# B. extra tests
X = f'--config {a.extra_config} --workers {a.workers} --extra-tests --save-model'
VARIANTS = [('sup', ''), ('mt', ''), ('fixmatch', ''), ('caustd', ''), ('caustd', ' --tag nocausal --no-causal'),
            ('caustd', ' --tag noisebank --bank-mode noise')]
for ds in ('PCOS-US', 'PCOSGen'):
    for k in range(5):
        for m, fl in VARIANTS:
            J.append(f'-\tpython scripts/04_train_cats.py {X} --method {m} --dataset {ds} --fold {k} --seed 0{fl}')

# prepare the extra-test folder: same manifest, image cache and ADiS samples as the main runs
if os.path.exists(os.path.join(OUT, 'manifest.csv')):
    os.makedirs(os.path.join(XOUT, 'adis'), exist_ok=True)
    for f in ('manifest.csv', 'image_cache.npz'):
        if os.path.exists(os.path.join(OUT, f)) and not os.path.exists(os.path.join(XOUT, f)):
            shutil.copy(os.path.join(OUT, f), XOUT)
    for d in sorted(os.listdir(os.path.join(OUT, 'adis'))) if os.path.isdir(os.path.join(OUT, 'adis')) else []:
        link = os.path.join(XOUT, 'adis', d)
        if not os.path.exists(link):
            os.symlink(os.path.join(OUT, 'adis', d), link)
else:
    print(f'note: {OUT}/manifest.csv not found yet; run this script again after scripts/01_build_manifest.py and the '
          'ADiS jobs, before starting the extra-test jobs')

os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
open(a.out, 'w').write('\n'.join(J) + '\n')
print(f'{len(J)} jobs -> {a.out}')
