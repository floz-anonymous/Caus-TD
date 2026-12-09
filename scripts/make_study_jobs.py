"""Job list for the label-budget study and the ADiS architecture ablation (format: see scripts/gpu_pool.py).
 A. Label-budget study (Supplementary S7, Table S13): sup / mt (TS w/o ADiS, no causality) / caustd at 1, 5, 10 %,
    both datasets, 5 folds, seed 0 (20 % = main runs).
 B. ADiS architecture ablation (Supplementary S8, Table S15) on PCOSGen, 5 folds, seed 0: J in {2,3} x r in {4,8},
    plus a U-Net-style variant (full-resolution skip). Each: train ADiS on the fold's training clusters, then Caus-TD."""
import argparse, os
ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--adis-extra', required=True, help='args of the chosen ADiS variant (epochs, pred, band)')
ap.add_argument('--out', default='runs/jobs_studies.txt')
a = ap.parse_args()
import yaml
OUT = os.path.expandvars(yaml.safe_load(open(a.config))['out_dir'])
C = f'--config {a.config} --workers 2'
J = []
def kept(ds, k, tag=''): return os.path.join(OUT, 'adis', f'{ds}__fold{k}{tag}', 'kept.csv')
for ds in ('PCOS-US', 'PCOSGen'):
    for k in range(5):
        for lf in ('0.01', '0.05', '0.10'):
            for m in ('sup', 'mt', 'caustd'):
                req = kept(ds, k) if m == 'caustd' else '-'
                J.append(f'{req}\tpython scripts/04_train_cats.py {C} --method {m} --dataset {ds} --fold {k} --seed 0 '
                         f'--tag lf{lf} --labeled-fraction {lf}')
VAR = {'_J2r4': '--cra-blocks 2 --r 4', '_J2r8': '--cra-blocks 2 --r 8', '_J3r8': '--cra-blocks 3 --r 8',
       '_unet': '--cra-blocks 3 --r 4 --full-skip'}
for tag, fl in VAR.items():
    for k in range(5):
        J.append(f'-\tpython scripts/02_adis.py {C} --dataset PCOSGen --fold {k} {a.adis_extra} {fl} --adis-tag {tag}')
        J.append(f'{kept("PCOSGen", k, tag)}\tpython scripts/04_train_cats.py {C} --method caustd --dataset PCOSGen '
                 f'--fold {k} --seed 0 --tag adis{tag} --adis-tag {tag}')
os.makedirs(os.path.dirname(a.out), exist_ok=True)
open(a.out, 'w').write('\n'.join(J) + '\n'); print(len(J), 'jobs ->', a.out)
