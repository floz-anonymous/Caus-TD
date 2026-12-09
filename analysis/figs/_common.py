"""Shared helpers for the figure scripts: run records, method names, families, output folder.

Every figure script reads only files under results/ (or $CAUSTD_RESULTS) unless stated otherwise, prints the numbers
it plots, and writes a PNG and a PDF to runs/figures/ (or --out)."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402,F401

RESULTS = os.environ.get('CAUSTD_RESULTS', os.path.join(ROOT, 'results'))
FAMILY = {'sup': 'Component-matched', 'mt': 'Component-matched', 'fixmatch': 'Component-matched',
          'habit': 'Semi-supervised', 'hdpan': 'Semi-supervised', 'mcssal': 'Semi-supervised',
          'ssmt': 'Semi-supervised', 'promptmatch': 'Semi-supervised',
          'camil': 'Causal / confounder', 'capc': 'Causal / confounder', 'caima': 'Causal / confounder',
          'stcem': 'Causal / confounder', 'bankcausal': 'Causal / confounder',
          'diffaug': 'Diffusion-based', 'diffmicv2': 'Diffusion-based',
          'cystnet': 'Ultrasound-specific', 'attrguide': 'Ultrasound-specific', 'caustd': 'Caus-TD'}
COLOR = {'Component-matched': '#7f7f7f', 'Semi-supervised': '#1f77b4', 'Causal / confounder': '#2ca02c',
         'Diffusion-based': '#9467bd', 'Ultrasound-specific': '#8c564b', 'Caus-TD': '#d62728'}
METHODS = list(FAMILY)


def nice(name):
    from tables import NICE
    return NICE.get(name, name)


def args(desc, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument('--runs', default=os.path.join(RESULTS, 'all_runs.csv'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs', 'figures'))
    if extra:
        extra(ap)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return a


def load_runs(path):
    R = pd.read_csv(path)
    R['tag'] = R.tag.fillna('').astype(str)
    R['name'] = R.method + R.tag.map(lambda t: f'_{t}' if t else '')
    return R


def main_runs(R):
    """The 18 compared methods under the within-dataset protocol (5 folds x 3 seeds)."""
    return R[(R.protocol == 'within') & (R.tag == '') & R.method.isin(METHODS)]


def save(fig, out, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{stem}.{ext}'), dpi=200, bbox_inches='tight')
    print('wrote', os.path.join(out, stem + '.png'))


def pct(x):
    return np.asarray(x, float) * 100
