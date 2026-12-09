"""Summary of the supporting studies from the per-run outputs: settings ranked by validation balanced accuracy
(Supplementary Table S12; the validation score is not in all_runs.csv), label-budget study (S7) and ADiS architecture
ablation with SSIM statistics (S8).

    python analysis/study_report.py <out_dir> <report.md>
"""
import sys, os, json, glob, numpy as np, pandas as pd
OUT, dst = os.path.expandvars(sys.argv[1]), sys.argv[2]
rows = []
for f in glob.glob(os.path.join(OUT, 'runs', '*', 'result.json')):
    r = json.load(open(f))
    rows.append(dict(method=r['method'], tag=r['tag'] or '', dataset=r['dataset'], fold=r['fold'], seed=r['seed'],
                     protocol=r['protocol'], val=r['best_val_bacc'], **{f'test_{k}': v for k, v in (r.get('test') or {}).items()},
                     **{f'ext_{k}': v for k, v in (r.get('external') or {}).items()}))
R = pd.DataFrame(rows); W = R[R.protocol == 'within']
ms = lambda x: f'{np.nanmean(x)*100:.1f} ± {np.nanstd(x)*100:.1f}'
md = ['# Supporting studies\n']
md.append('## Caus-TD settings ranked by VALIDATION bacc (PCOSGen, seed 0, 5 folds)\n\n| Setting | val bacc | test bacc | test AUC | OvUS bacc |\n|---|---|---|---|---|')
c = W[(W.method == 'caustd') & (W.seed == 0) & (W.dataset == 'PCOSGen') & ~W.tag.str.startswith(('lf', 'adis'))]
for tag, g in sorted(c.groupby('tag'), key=lambda t: -t[1].val.mean()):
    md.append(f'| {tag or "default (all λ=1)"} | {ms(g.val)} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.ext_bacc)} |')
md.append('\n## Labeled-fraction study (seed 0, 5 folds; 20 % = main runs seed 0)\n')
for ds in ('PCOSGen', 'PCOS-US'):
    md.append(f'\n### {ds}\n\n| Labeled | Method | bacc | AUC | F1 | OvUS bacc | OvUS AUC |\n|---|---|---|---|---|---|---|')
    for lf in ('lf0.01', 'lf0.05', 'lf0.10', ''):
        for m in ('sup', 'mt', 'caustd'):
            g = W[(W.dataset == ds) & (W.method == m) & (W.tag == lf) & (W.seed == 0)]
            if len(g):
                md.append(f'| {lf[2:] or "0.20"} | {m} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.test_f1)} | {ms(g.ext_bacc)} | {ms(g.ext_auc)} |')
md.append('\n## ADiS architecture ablation (PCOSGen, seed 0, 5 folds)\n\n| ADiS variant | SSIM mean | kept % | Caus-TD bacc | AUC | OvUS bacc |\n|---|---|---|---|---|---|')
for tag, name in (('', 'ED + CRA (J=3, r=4) [default]'), ('adis_J2r4', 'ED + CRA (J=2, r=4)'), ('adis_J2r8', 'ED + CRA (J=2, r=8)'),
                  ('adis_J3r8', 'ED + CRA (J=3, r=8)'), ('adis_unet', 'U-Net-style (full-res skip)')):
    g = W[(W.dataset == 'PCOSGen') & (W.method == 'caustd') & (W.tag == tag) & (W.seed == 0)]
    suf = tag.replace('adis', '')
    st = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, 'adis', f'PCOSGen__fold[0-9]{suf}', 'stats.json'))]
    ss = np.mean([s['ssim_mean'] for s in st]) if st else np.nan
    kp = np.mean([s['n_kept'] / s['n_generated'] for s in st]) * 100 if st else np.nan
    md.append(f'| {name} | {ss:.3f} | {kp:.0f} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.ext_bacc)} |')
open(dst, 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
