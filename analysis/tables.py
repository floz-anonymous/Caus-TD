#!/usr/bin/env python3
"""Tables of the paper from the run records alone (no GPU, no images).

    python analysis/tables.py                       # reads results/all_runs.csv and results/extra_tests_runs.csv
    python analysis/tables.py --runs <file> --extra <file> --out tables.md

Reproduces Table II and Supplementary Tables S2-S5 and S7 (main comparison, all metrics, Wilcoxon signed-rank with
Holm correction), S8 (cross-dataset), S9-S10 (ablation), S11 (loss weights), S13 (label budget), S16 (synthetic
perturbations), S17-S18 (harmonisation and acquisition probes, from the extra-test runs), the label-probe numbers of
Section S10 and the Spearman correlations of Fig. 1(d).

Not reproducible from the run records: the paired cluster-bootstrap intervals (Table S6, CI column of Table II) need
the per-image predictions of every run (analysis/paired_ci.py; output in results/ci_runlevel.md), and Table S12
needs the validation scores (analysis/study_report.py).

All numbers are cluster-weighted unless the column name contains "img". Mean +/- std over runs, std with ddof = 0.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.environ.get('CAUSTD_RESULTS', os.path.join(ROOT, 'results'))

NICE = {'sup': 'Supervised', 'mt': 'Mean Teacher', 'fixmatch': 'FixMatch', 'habit': 'HABIT', 'hdpan': 'HD-PAN',
        'mcssal': 'MCSSAL', 'ssmt': 'SSMT', 'promptmatch': 'PromptMatch', 'camil': 'CaMIL', 'capc': 'CaPC',
        'caima': 'CaIMA', 'stcem': 'ST-CEM', 'bankcausal': 'BankCausal', 'diffaug': 'DiffAug',
        'diffmicv2': 'DiffMIC-v2', 'cystnet': 'CystNet', 'attrguide': 'AttrGuide', 'caustd': 'Caus-TD (ours)',
        'caustd_sel': 'Caus-TD, lambda_CR = 0.1 (validation-selected)', 'sup_full': 'Supervised, 100% labels',
        'caustd_nocausal': 'Caus-TD w/o causal module', 'caustd_noisebank': 'Caus-TD, noise control'}
ORDER = ['sup', 'mt', 'fixmatch', 'habit', 'hdpan', 'mcssal', 'ssmt', 'promptmatch', 'camil', 'capc', 'caima',
         'stcem', 'bankcausal', 'diffaug', 'diffmicv2', 'cystnet', 'attrguide']
METRICS = ['acc', 'bacc', 'precision', 'recall', 'specificity', 'f1', 'auc']
ABLATION = [('', 'Full Caus-TD'), ('nob', 'w/o L_b'), ('nocausal', 'w/o causal module (plain head)'),
            ('nocon', 'w/o L_con'), ('nocr', 'w/o L_CR'), ('noisebank', 'Gaussian noise instead of bank'),
            ('nosyn', 'w/o ADiS images'), ('sel', 'lambda_CR = 0.1 (validation-selected)'),
            ('stratbank', 'label-conditioned bank sampling'), ('unfiltered', 'unfiltered ADiS images')]
SENS = [('', 'all lambda = 1 (default)')] + [(f'{k}{v}', f'lambda_{n} = {v}') for k, n in
                                             (('lb', 'b'), ('lcon', 'con'), ('lcr', 'CR')) for v in ('0.1', '0.5', '2.0')]
PERT = [('gain_low', 'Gain x0.7'), ('gain_high', 'Gain x1.3'), ('contrast_low', 'Contrast x0.6'),
        ('speckle', 'Speckle noise'), ('blur', 'Gaussian blur'), ('overlay', 'Text / caliper overlay')]


def ms(x):
    x = np.asarray(x, float) * 100
    x = x[~np.isnan(x)]
    return f'{x.mean():.1f} ± {x.std():.1f}' if len(x) else '–'


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def fmt_p(p):
    return '–' if p is None or np.isnan(p) else f'{p:.3g}'


def paired_tests(sub, role, metric, ref='caustd'):
    """Holm-corrected Wilcoxon p of `ref` vs every other method (paired by fold and seed).
    The family is every comparison within one dataset and evaluation set (17 methods + the 100%-label reference)."""
    ours = sub[sub.name == ref]; raw = {}
    for name, g in sub.groupby('name'):
        if name in (ref, 'caustd_sel'):
            continue
        j = ours.merge(g, on=['fold', 'seed'], suffixes=('_o', '_b'))
        c = f'{role}_{metric}'
        d = (j[c + '_o'] - j[c + '_b']).abs().sum() if len(j) else 0
        raw[name] = wilcoxon(j[c + '_o'], j[c + '_b']).pvalue if len(j) >= 5 and d > 0 else np.nan
    names = [n for n, v in raw.items() if not np.isnan(v)]
    adj = dict(zip(names, holm([raw[n] for n in names]))) if names else {}
    return {n: adj.get(n, np.nan) for n in raw}


def main_tables(R, md):
    W = R[(R.protocol == 'within') & ((R.tag == '') | R.name.isin(['sup_full', 'caustd_sel']))]
    titles = {('PCOS-US', 'test'): 'Table S2 — in-domain test folds of PCOS-US',
              ('PCOSGen', 'test'): 'Table S3 (Table II, left) — in-domain test folds of PCOSGen',
              ('PCOS-US', 'external'): 'Table S4 (Table II, right) — external test on OvUS-301, trained on PCOS-US',
              ('PCOSGen', 'external'): 'Table S5 — external test on OvUS-301, trained on PCOSGen'}
    for (ds, role), title in titles.items():
        sub = W[W.dataset == ds]
        if sub.empty or f'{role}_bacc' not in sub:
            continue
        pb, pa = paired_tests(sub, role, 'bacc'), paired_tests(sub, role, 'auc')
        md += [f'\n## {title} (%)\n', '| Method | runs | ' + ' | '.join(METRICS) + ' | p (bacc) | p (AUC) |',
               '|' + '---|' * (len(METRICS) + 4)]
        for name in ORDER + ['sup_full', 'caustd', 'caustd_sel']:
            g = sub[sub.name == name]
            if g.empty:
                continue
            md.append(f'| {NICE.get(name, name)} | {len(g)} | ' + ' | '.join(ms(g[f'{role}_{m}']) for m in METRICS)
                      + f' | {fmt_p(pb.get(name))} | {fmt_p(pa.get(name))} |')

    md.append('\n## Table S7 — unweighted image-level metrics (every image counts)\n')
    md += ['| Setting | Method | bacc | AUC | images | effective n (clusters) |', '|---|---|---|---|---|---|']
    for ds, role, label in (('PCOS-US', 'test', 'PCOS-US test folds'), ('PCOSGen', 'test', 'PCOSGen test folds'),
                            ('PCOS-US', 'external', 'PCOS-US → OvUS-301'), ('PCOSGen', 'external', 'PCOSGen → OvUS-301')):
        sub = W[W.dataset == ds]
        for name in ('sup', 'mt', 'fixmatch', 'sup_full', 'caustd'):
            g = sub[sub.name == name]
            if g.empty or f'{role}_img_bacc' not in g:
                continue
            md.append(f'| {label} | {NICE[name]} | {ms(g[f"{role}_img_bacc"])} | {ms(g[f"{role}_img_auc"])} | '
                      f'{g[f"{role}_n"].mean():.0f} | {g[f"{role}_n_eff"].mean():.0f} |')

    md.append('\n## Fig. 1(d) — in-domain vs. external balanced accuracy over the 18 methods (Spearman)\n')
    md.append('On PCOS-US the in-domain means are saturated (16 of 18 within 0.05 points of 100 %), so the sign of rho '
              'depends on differences far below one tenth of a point: on unrounded means rho = -0.14, on means rounded '
              'to 0.1 points (as plotted in Fig. 1(d)) rho = +0.14; p = 0.57 either way.\n')
    for ds in ('PCOS-US', 'PCOSGen'):
        g = W[(W.dataset == ds) & W.name.isin(ORDER + ['caustd'])].groupby('name')[
            ['test_bacc', 'external_bacc', 'test_auc', 'external_auc']].mean()
        if len(g) > 2:
            rb = spearmanr(g.test_bacc, g.external_bacc)
            r1 = spearmanr((g.test_bacc * 100).round(1), (g.external_bacc * 100).round(1))
            ra = spearmanr(g.test_auc, g.external_auc)
            md.append(f'- trained on {ds} ({len(g)} methods): in-domain bacc {g.test_bacc.min()*100:.1f}–'
                      f'{g.test_bacc.max()*100:.1f} %, external bacc {g.external_bacc.min()*100:.1f}–'
                      f'{g.external_bacc.max()*100:.1f} %; bacc rho = {rb.statistic:+.2f} (p = {rb.pvalue:.2f}), '
                      f'on means rounded to 0.1: {r1.statistic:+.2f} (p = {r1.pvalue:.2f}); '
                      f'AUC rho = {ra.statistic:+.2f} (p = {ra.pvalue:.2f})')


def cross_table(R, md):
    C = R[(R.protocol == 'cross') & ((R.tag == '') | (R.name == 'caustd_sel'))]
    if C.empty:
        return
    md += ['\n## Table S8 — cross-dataset protocol (%; three seeds; shared clusters removed)\n',
           '| Trained on | Method | target bacc | target AUC | OvUS-301 bacc | OvUS-301 AUC |', '|---|---|---|---|---|---|']
    for ds in ('PCOS-US', 'PCOSGen'):
        for name in ORDER + ['caustd', 'caustd_sel']:
            g = C[(C.dataset == ds) & (C.name == name)]
            if len(g):
                md.append(f'| {ds} | {NICE.get(name, name)} | {ms(g.test_bacc)} | {ms(g.test_auc)} | '
                          f'{ms(g.external_bacc)} | {ms(g.external_auc)} |')
    md.append('\nFig. 9 uses the target AUC above (PCOSGen → PCOS-US, PCOS-US → PCOSGen) and the external AUC of '
              'Table S5 (PCOSGen → OvUS-301).')


def ablation_tables(R, md):
    A = R[(R.protocol == 'within') & (R.method == 'caustd') & (R.seed == 0)]
    for ds, t in (('PCOS-US', 'S9'), ('PCOSGen', 'S10')):
        sub = A[A.dataset == ds]
        if sub.empty:
            continue
        md += [f'\n## Table {t} — ablation, trained on {ds} (%; seed 0, five folds)' +
               (' — external columns = Fig. 8' if ds == 'PCOS-US' else '') + '\n',
               '| Variant | test bacc | test AUC | test F1 | OvUS-301 bacc | OvUS-301 AUC |', '|---|---|---|---|---|---|']
        for tag, label in ABLATION:
            g = sub[sub.tag == tag]
            if len(g):
                md.append(f'| {label} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.test_f1)} | '
                          f'{ms(g.external_bacc)} | {ms(g.external_auc)} |')
    S = A[(A.dataset == 'PCOSGen')]
    if S.tag.str.startswith('lcr').any():
        md += ['\n## Table S11 — loss-weight sensitivity (PCOSGen test folds, %; seed 0, five folds)\n',
               '| Setting | bacc | AUC |', '|---|---|---|']
        for tag, label in SENS:
            g = S[S.tag == tag]
            if len(g):
                md.append(f'| {label} | {ms(g.test_bacc)} | {ms(g.test_auc)} |')


def label_budget(R, md):
    L = R[(R.protocol == 'within') & (R.seed == 0) & R.method.isin(['sup', 'mt', 'caustd'])
          & ((R.tag == '') | R.tag.str.startswith('lf'))]
    if not L.tag.str.startswith('lf').any():
        return
    md += ['\n## Table S13 — label budget (%; seed 0, five folds; 20 % = the main runs)\n',
           '| Trained on | Labeled | Method | test bacc | test AUC | test F1 | OvUS-301 bacc | OvUS-301 AUC |',
           '|---|---|---|---|---|---|---|---|']
    for ds in ('PCOS-US', 'PCOSGen'):
        for tag, lab in (('lf0.01', '1%'), ('lf0.05', '5%'), ('lf0.10', '10%'), ('', '20%')):
            for m in ('sup', 'mt', 'caustd'):
                g = L[(L.dataset == ds) & (L.method == m) & (L.tag == tag)]
                if len(g):
                    md.append(f'| {ds} | {lab} | {NICE[m]} | {ms(g.test_bacc)} | {ms(g.test_auc)} | {ms(g.test_f1)} | '
                              f'{ms(g.external_bacc)} | {ms(g.external_auc)} |')


def perturbation_table(R, md):
    W = R[(R.protocol == 'within') & (R.tag == '') & R.method.isin(['sup', 'mt', 'fixmatch', 'caustd'])]
    if 'pert_blur_flip' not in W or W.pert_blur_flip.isna().all():
        return
    names = ['sup', 'mt', 'fixmatch', 'caustd']
    md += ['\n## Table S16 — synthetic perturbations of the in-domain test images: accuracy / flip rate '
           '(%; all within-dataset runs of both development datasets)\n',
           '| Perturbation | ' + ' | '.join(NICE[n] for n in names) + ' |', '|' + '---|' * (len(names) + 1)]
    md.append('| Clean | ' + ' | '.join(f'{ms(W[W.method == n].test_acc)} / –' for n in names) + ' |')
    for k, label in PERT:
        md.append(f'| {label} | ' + ' | '.join(f'{ms(W[W.method == n][f"pert_{k}_acc"])} / '
                                                f'{ms(W[W.method == n][f"pert_{k}_flip"])}' for n in names) + ' |')
    P = R[(R.method == 'caustd') & (R.tag == '') & R.probe_f_cau_auc.notna()]
    if len(P):
        md.append('\n## Label probes on F_cau / F_con (Section S10; default Caus-TD)\n')
        for (proto, ds), g in P.groupby(['protocol', 'dataset']):
            md.append(f'- {proto}, trained on {ds} ({len(g)} runs): F_cau {ms(g.probe_f_cau_auc)}, '
                      f'F_con {ms(g.probe_f_con_auc)}')


def extra_tables(X, md):
    X = X.copy(); X['tag'] = X.tag.fillna('')
    X['name'] = X.method + X.tag.map(lambda t: f'_{t}' if t else '')
    names = ['sup', 'mt', 'fixmatch', 'caustd_nocausal', 'caustd_noisebank', 'caustd']
    md += ['\n## Table S17 — acquisition harmonisation of the test images (%; seed 0, five folds)\n',
           '| Trained on | Method | clean bacc | harmonised bacc | flip rate | harmonised OvUS-301 bacc |',
           '|---|---|---|---|---|---|']
    for ds in ('PCOS-US', 'PCOSGen'):
        for n in names:
            g = X[(X.dataset == ds) & (X.name == n)]
            if len(g):
                md.append(f'| {ds} | {NICE[n]} | {ms(g.test_bacc)} | {ms(g.harmonized_bacc)} | '
                          f'{ms(g.harmonized_flip_rate)} | {ms(g.harmonized_external_bacc)} |')
    md += ['\n## Table S18 / Fig. 7 — acquisition probes: linear-probe AUC (%), within-class median split '
           '(seed 0, five folds; image level)\n',
           '| Dataset | Model | brightness: feature / F_cau | brightness: F_con | black border: feature / F_cau | '
           'black border: F_con |', '|---|---|---|---|---|---|']
    for ds in ('PCOS-US', 'PCOSGen'):
        for n in names:
            g = X[(X.dataset == ds) & (X.name == n)]
            if len(g):
                md.append(f'| {ds} | {NICE[n]} | {ms(g.acq_brightness_f_cau_auc)} | {ms(g.acq_brightness_f_con_auc)} | '
                          f'{ms(g.acq_black_fraction_f_cau_auc)} | {ms(g.acq_black_fraction_f_con_auc)} |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=os.path.join(RES, 'all_runs.csv'))
    ap.add_argument('--extra', default=os.path.join(RES, 'extra_tests_runs.csv'))
    ap.add_argument('--out', default=None, help='write Markdown here (default: print only)')
    a = ap.parse_args()
    R = pd.read_csv(a.runs)
    R['tag'] = R.tag.fillna('').astype(str)
    R['name'] = R.method + R.tag.map(lambda t: f'_{t}' if t else '')
    md = [f'# Tables from {os.path.basename(a.runs)} ({len(R)} runs)\n',
          'Cluster-weighted metrics, threshold 0.5; mean ± std over runs. p: Wilcoxon signed-rank against Caus-TD over '
          'paired (fold, seed) runs, Holm-corrected within each dataset and evaluation set.']
    main_tables(R, md); cross_table(R, md); ablation_tables(R, md); label_budget(R, md); perturbation_table(R, md)
    if a.extra and os.path.exists(a.extra):
        extra_tables(pd.read_csv(a.extra), md)
    text = '\n'.join(md) + '\n'
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
