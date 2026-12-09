"""Summary of the extra tests: (1) acquisition harmonisation of the test images (Supplementary Table S17), (2)
acquisition probes (Table S18, Fig. 7) -- both from the seed-0 re-runs with --extra-tests -- and (3) the
validation-selected Caus-TD (lambda_CR = 0.1, tag 'sel') against the component-matched baselines.

    python analysis/extra_tests_report.py <extra_out_dir> <out_dir> <report.md>
"""
import sys, os, json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
EXTRA, X0, dst = [os.path.expandvars(p) for p in sys.argv[1:4]]
def load(root):
    rows = []
    for f in glob.glob(os.path.join(root, 'runs', '*', 'result.json')):
        r = json.load(open(f)); d = dict(method=r['method'], tag=r['tag'] or '', dataset=r['dataset'], fold=r['fold'],
                                          seed=r['seed'], protocol=r['protocol'], val=r['best_val_bacc'])
        for role in ('test', 'external'):
            for k, v in (r.get(role) or {}).items(): d[f'{role}_{k}'] = v
        cf = r.get('counterfactual_harmonize') or {}
        d.update(cf_flip=cf.get('flip_rate'), cf_bacc=cf.get('bacc'), cf_auc=cf.get('auc'))
        cfe = r.get('counterfactual_harmonize_external') or {}
        d.update(cfe_bacc=cfe.get('bacc'), cfe_auc=cfe.get('auc'))
        for k, v in (r.get('acq_probe') or {}).items(): d['acq_' + k] = v
        rows.append(d)
    R = pd.DataFrame(rows); R['name'] = R.method + R.tag.map(lambda t: f'_{t}' if t else '')
    return R
ms = lambda x: f'{np.nanmean(x)*100:.1f} ± {np.nanstd(x)*100:.1f}' if len(x) else '–'
md = ['# Extra tests\n']
A = load(EXTRA); A = A[A.tag != 'codecheck']
md.append('## Counterfactual acquisition harmonisation (seed 0, 5 folds): test images histogram-matched to the pooled training reference + JPEG q50\n')
md.append('| Dataset | Method | clean bacc | harmonised bacc | flip rate | harmonised OvUS bacc |\n|---|---|---|---|---|---|')
for ds in ('PCOS-US', 'PCOSGen'):
    for n in ('sup', 'mt', 'fixmatch', 'caustd_nocausal', 'caustd_noisebank', 'caustd'):
        g = A[(A.dataset == ds) & (A.name == n)]
        if len(g): md.append(f'| {ds} | {n} | {ms(g.test_bacc)} | {ms(g.cf_bacc)} | {ms(g.cf_flip)} | {ms(g.cfe_bacc)} |')
md.append('\n## Acquisition probes: linear-probe AUC for within-class median-split attributes (50 = no information)\n')
md.append('| Dataset | Method | brightness F_cau | brightness F_con | black-border F_cau | black-border F_con |\n|---|---|---|---|---|---|')
for ds in ('PCOS-US', 'PCOSGen'):
    for n in ('sup', 'mt', 'fixmatch', 'caustd_nocausal', 'caustd_noisebank', 'caustd'):
        g = A[(A.dataset == ds) & (A.name == n)]
        if len(g): md.append(f'| {ds} | {n} | {ms(g.get("acq_brightness_f_cau_auc", []))} | {ms(g.get("acq_brightness_f_con_auc", pd.Series(dtype=float)).dropna())} | '
                             f'{ms(g.get("acq_black_fraction_f_cau_auc", []))} | {ms(g.get("acq_black_fraction_f_con_auc", pd.Series(dtype=float)).dropna())} |')
B = load(X0); W = B[B.protocol == 'within']
md.append('\n## Validation-selected Caus-TD (lambda_CR = 0.1) vs baselines, 5 folds x 3 seeds, Wilcoxon on paired (fold, seed), Holm\n')
for role in ('test', 'external'):
    for ds in ('PCOS-US', 'PCOSGen'):
        md.append(f'\n### {role} — {ds}\n\n| Method | bacc | AUC | p bacc (Holm) | p AUC (Holm) |\n|---|---|---|---|---|')
        sel = W[(W.dataset == ds) & (W.name == 'caustd_sel')]
        names = ['sup', 'mt', 'fixmatch', 'caustd']; ps = {}
        for n in names:
            g = W[(W.dataset == ds) & (W.name == n)]; j = sel.merge(g, on=['fold', 'seed'], suffixes=('_s', '_b'))
            out = []
            for met in ('bacc', 'auc'):
                c = f'{role}_{met}'
                out.append(wilcoxon(j[c + '_s'], j[c + '_b']).pvalue if len(j) >= 5 and (j[c + '_s'] - j[c + '_b']).abs().sum() > 0 else np.nan)
            ps[n] = out
        for k in range(2):
            raw = np.array([ps[n][k] for n in names]); ok = ~np.isnan(raw); o = np.argsort(np.where(ok, raw, 9)); m = ok.sum(); run = 0
            for i, j_ in enumerate(o[:m]):
                run = max(run, min(1, (m - i) * raw[j_])); ps[names[j_]][k] = run
        for n in names + ['caustd_sel']:
            g = W[(W.dataset == ds) & (W.name == n)]
            pp = ps.get(n, ['', ''])
            f = lambda v: f'{v:.3g}' if isinstance(v, float) and not np.isnan(v) else ('–' if n != 'caustd_sel' else '')
            md.append(f'| {n} | {ms(g[f"{role}_bacc"])} | {ms(g[f"{role}_auc"])} | {f(pp[0])} | {f(pp[1])} |')
C = B[(B.protocol == 'cross')]
md.append('\n## Cross-dataset incl. validation-selected Caus-TD (3 seeds)\n\n| Train on | Method | target bacc | target AUC | OvUS bacc | OvUS AUC |\n|---|---|---|---|---|---|')
for ds in ('PCOS-US', 'PCOSGen'):
    for n in ('sup', 'mt', 'fixmatch', 'caustd', 'caustd_sel'):
        g = C[(C.dataset == ds) & (C.name == n)]
        if len(g): md.append(f'| {ds} | {n} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.external_bacc)} | {ms(g.external_auc)} |')
open(dst, 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
