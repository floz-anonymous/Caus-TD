#!/usr/bin/env python3
"""Build tiny fake copies of the three dataset layouts for the CPU smoke test (tests/smoke_cpu.sh).

    python tests/make_fake_data.py                    # synthetic images, written to data/fake
    python tests/make_fake_data.py SRC_FOLDER [DST]   # copies of the .jpg files found under SRC_FOLDER (260 or more)

Without SRC_FOLDER the images are synthetic: speckled fan-shaped sectors with dark elliptical "follicles" and a
class-independent random layout, so no real data are needed. The layouts include exact and near duplicates, so the
duplicate audit and the cluster-level splits are exercised. The labels are arbitrary; the smoke test checks that
every stage runs, not what it learns."""
import os
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

N_NEEDED = 260


def synthetic(i, size=160):
    rng = np.random.default_rng(1000 + i)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w]
    ang = np.arctan2(xx - w / 2, yy + 10)                                  # fan-shaped sector
    sector = (np.abs(ang) < 0.75) & (np.hypot(xx - w / 2, yy + 10) < h * 1.05)
    img = rng.gamma(2.0, 30.0, (h, w)) * sector                           # speckle
    for _ in range(rng.integers(3, 12)):                                  # anechoic follicles
        cy, cx = rng.integers(20, h - 20), rng.integers(20, w - 20)
        ry, rx = rng.integers(4, 16), rng.integers(4, 16)
        img[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1] *= 0.15
    img += rng.normal(0, 8, (h, w)) * sector
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert('RGB')


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    dst = sys.argv[2] if len(sys.argv) > 2 else 'data/fake'
    random.seed(0)
    if src:
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs if f.lower().endswith('.jpg'))
        if len(files) < N_NEEDED:
            sys.exit(f'{src}: found {len(files)} .jpg files, need at least {N_NEEDED}')
        random.shuffle(files)
        imgs = [lambda p=p: Image.open(p).convert('RGB') for p in files[:N_NEEDED]]
    else:
        imgs = [lambda i=i: synthetic(i) for i in range(N_NEEDED)]

    def save(im, p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        im.save(p)

    # PCOS-US layout: class folders; every third image also as a slightly brighter near-duplicate
    for i, load in enumerate(imgs[:60]):
        im = load(); c = 'infected' if i % 2 else 'notinfected'
        save(im, f'{dst}/pcos_us/data/train/{c}/img_{i}.jpg')
        if i % 3 == 0:
            save(ImageEnhance.Brightness(im).enhance(1.05), f'{dst}/pcos_us/data/train/{c}/img_{i}_dup.jpg')
    # PCOSGen layout: two releases, each an image folder plus a label table
    for rel, chunk in (('pcosgen_train', imgs[60:150]), ('pcosgen_test', imgs[150:200])):
        rows = []
        for i, load in enumerate(chunk):
            n = f'image{i}.jpg'
            save(load(), f'{dst}/{rel}/images/{n}')
            rows.append(dict(imagePath=n, Healthy=i % 2))
        os.makedirs(f'{dst}/{rel}', exist_ok=True)
        pd.DataFrame(rows).to_excel(f'{dst}/{rel}/labels.xlsx', index=False)
    # OvUS-301 layout: three class folders
    for i, load in enumerate(imgs[200:260]):
        c = ['PCO', 'Dominant_Follicle', 'Normal'][i % 3]
        save(load(), f'{dst}/ovus/extracted/{c}/{c}_{i}.jpg')
    print('fake data at', os.path.abspath(dst), '(synthetic images)' if not src else f'(from {src})')


if __name__ == '__main__':
    main()
