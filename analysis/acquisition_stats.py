#!/usr/bin/env python3
"""Per-image acquisition statistics (file size, mean brightness, black-border fraction, image size) for every image
in the manifest. Input of Fig. 1(a)-(c) and of the class-wise gap in docs/PROTOCOL.md, section 3.

    python analysis/acquisition_stats.py --config configs/data.yaml [--out results/acquisition_stats.csv]

The black-border fraction is the share of pixels with grey value < 10. Paths are written relative to the data root.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
from PIL import Image

from caustd.utils import load_cfg

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--out', default='results/acquisition_stats.csv')
a = ap.parse_args()
cfg = load_cfg(a.config)
OUT = os.path.expandvars(os.path.expanduser(cfg['out_dir']))
root = os.path.expandvars(os.path.expanduser(cfg['root']))
man = pd.read_csv(os.path.join(OUT, 'manifest.csv'))
rows = []
for p, ds, lab, cl in zip(man.path, man.dataset, man.label, man.cluster):
    im = Image.open(p)
    g = np.asarray(im.convert('L'), dtype=np.float32)
    rows.append(dict(path=os.path.relpath(p, root), dataset=ds, label=int(lab), cluster=cl,
                     file_kb=os.path.getsize(p) / 1024, brightness=g.mean(), black_fraction=(g < 10).mean(),
                     width=im.size[0], height=im.size[1]))
S = pd.DataFrame(rows)
S.to_csv(a.out, index=False, float_format='%.4f')
for ds, g in S.groupby('dataset'):
    print(f'\n{ds}')
    t = g.groupby('label').agg(median_kb=('file_kb', 'median'), mean_brightness=('brightness', 'mean'),
                               mean_black_fraction=('black_fraction', 'mean'), n=('path', 'size'))
    print(t.rename(index={1: 'PCOM+', 0: 'PCOM-'}).round(2).to_string())
    dims = g.groupby('label').apply(lambda d: set(zip(d.width, d.height)), include_groups=False)
    if len(dims) == 2:
        print('image dimensions occurring in both classes:', len(dims[0] & dims[1]))
