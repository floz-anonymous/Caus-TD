"""Run-level paired cluster-bootstrap CIs for Δbacc (Caus-TD − baseline), on the SAME estimand as the tables:
the mean over the paired (fold, seed) runs of the cluster-weighted balanced accuracy at threshold 0.5.
Each bootstrap replicate resamples duplicate clusters with replacement — within each test fold (in-domain) or once
for the shared external set — and applies the same resample to both methods and all seeds, so the pairing is kept.
Vectorised: per run and cluster we store the weighted fraction of correctly classified images (cluster weights sum
to 1, clusters are single-label), so a resample is a count vector over clusters.

    python analysis/paired_ci.py --runs <out_dir>/runs [--out results/ci_runlevel.md] [--B 2000]
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--runs', required=True, help='<out_dir>/runs')
ap.add_argument('--out', default='results/ci_runlevel.md')
ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--ref', default='caustd')
a = ap.parse_args()
rng = np.random.default_rng(0)
NAMES = ['sup', 'mt', 'fixmatch', 'habit', 'hdpan', 'mcssal', 'ssmt', 'camil', 'capc', 'caima', 'stcem', 'diffaug',
         'diffmicv2', 'cystnet', 'attrguide', 'bankcausal', 'promptmatch', 'sup_full']


def load(method, ds, role):
    """dict (fold, seed) -> DataFrame(cluster, label, correct) ; method 'sup_full' = sup with tag full."""
    m, tag = ('sup', '_full') if method == 'sup_full' else (method, '')
    out = {}
    for f in glob.glob(os.path.join(a.runs, f'{m}{tag}__{ds}__fold[0-9]__s[0-9]', f'predictions_{role}.csv')):
        k = os.path.basename(os.path.dirname(f)).split('__')
        fold, seed = int(k[2][4:]), int(k[3][1:])
        d = pd.read_csv(f)
        d['correct'] = ((d.prob >= 0.5).astype(int) == d.label).astype(float)
        out[(fold, seed)] = d[['cluster', 'label', 'correct']]
    return out


def cluster_table(d):
    g = d.groupby('cluster').agg(label=('label', 'first'), acc=('correct', 'mean'))   # weights 1/size -> mean
    return g


def run_level(A, B_, role):
    keys = sorted(set(A) & set(B_))
    if len(keys) < 5:
        return None
    # resampling units: clusters per fold (test) or the single external set
    groups = {}
    for k in keys:
        gkey = k[0] if role == 'test' else 'ext'
        if gkey not in groups:
            groups[gkey] = cluster_table(A[k]).index.values
    counts = {g: rng.multinomial(len(c), np.ones(len(c)) / len(c), size=a.B) for g, c in groups.items()}
    def boot_bacc(df, k):
        t = cluster_table(df); g = k[0] if role == 'test' else 'ext'
        t = t.reindex(groups[g]); n = counts[g]                    # B x C
        lab = t.label.values; acc = t.acc.values
        pos, neg = lab == 1, lab == 0
        r1 = (n[:, pos] * acc[pos]).sum(1) / np.maximum(n[:, pos].sum(1), 1e-9)
        r0 = (n[:, neg] * acc[neg]).sum(1) / np.maximum(n[:, neg].sum(1), 1e-9)
        valid = (n[:, pos].sum(1) > 0) & (n[:, neg].sum(1) > 0)
        return 0.5 * (r1 + r0), valid
    diffs, ok = [], np.ones(a.B, bool)
    for k in keys:
        ba, va = boot_bacc(A[k], k); bb, vb = boot_bacc(B_[k], k)
        diffs.append(ba - bb); ok &= va & vb
    d = np.mean(diffs, 0)[ok] * 100
    point = np.mean([0.5 * (cluster_table(A[k]).groupby('label').acc.mean().sum()) -
                     0.5 * (cluster_table(B_[k]).groupby('label').acc.mean().sum()) for k in keys]) * 100
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5), len(keys)


md = ['# Run-level paired cluster-bootstrap 95 % CIs of Δbacc (Caus-TD − baseline)\n',
      'Estimand = mean over paired (fold, seed) runs of cluster-weighted balanced accuracy (threshold 0.5), i.e. the same '
      'quantity as the mean columns of the main tables. B = %d cluster resamples (within fold for test; shared for external).\n' % a.B]
for role in ('test', 'external'):
    for ds in ('PCOS-US', 'PCOSGen'):
        R = load(a.ref, ds, role)
        md.append(f'\n## {role} — trained on {ds}\n\n| Baseline | paired runs | Δbacc (mean) | 95 % CI | CI excludes 0 |\n|---|---|---|---|---|')
        for n in NAMES:
            r = run_level(R, load(n, ds, role), role)
            if r is None:
                continue
            p, lo, hi, k = r
            md.append(f'| {n} | {k} | {p:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {"yes (Caus-TD higher)" if lo > 0 else ("yes (baseline higher)" if hi < 0 else "no")} |')
open(a.out, 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
