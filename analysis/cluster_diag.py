"""Diagnostics for the tau=6 clustering: cluster sizes, chaining, cross-dataset overlap, review montage."""
import sys, os, random, numpy as np, pandas as pd
from PIL import Image, ImageDraw
m = pd.read_csv(sys.argv[1]); out = sys.argv[2]
h = {p: np.array([int(c, 16) for c in x], dtype=np.uint8) for p, x in zip(m.path, m.phash)}
bits = lambda a, b: int(np.unpackbits(np.bitwise_xor(a, b)).sum())
g = m.groupby('global_cluster')
sz = g.size().sort_values(ascending=False)
print('cluster size distribution (all datasets):'); print(sz.value_counts().sort_index().tail(15).to_string())
print('\n10 largest clusters:')
for c in sz.index[:10]:
    d = m[m.global_cluster == c]; ps = [h[p] for p in d.path]
    sample = ps if len(ps) <= 150 else random.Random(0).sample(ps, 150)
    mx = max(bits(a, b) for i, a in enumerate(sample) for b in sample[i+1:]) if len(sample) > 1 else 0
    print(f'  gc={c} n={len(d)} datasets={d.dataset.value_counts().to_dict()} labels={d.label.value_counts().to_dict()} '
          f'releases={d.release.value_counts(dropna=False).to_dict()} max_intra_hamming={mx} in_manifest_fold={d.fold.unique().tolist()[:5]}')
print('\nclusters spanning datasets:')
multi = g.dataset.nunique(); multi = multi[multi > 1]
print(m[m.global_cluster.isin(multi.index)].groupby('global_cluster').dataset.agg(lambda s: tuple(sorted(s.unique()))).value_counts().to_string())
ov = m[(m.dataset == 'OvUS-301') & m.global_cluster.isin(multi.index)]
print(f'OvUS-301 images sharing a cluster with a training dataset: {len(ov)}')
print('\nfold column values:', m.fold.value_counts(dropna=False).to_dict())
# montage: 20 random borderline pairs (Hamming 5-6) from different files, within PCOS-US / PCOSGen
rows = []
for c, d in g:
    if len(d) < 2 or len(d) > 40: continue
    ps = d.path.tolist()
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            k = bits(h[ps[i]], h[ps[j]])
            if 5 <= k <= 6: rows.append((ps[i], ps[j], k, d.dataset.iloc[0]))
random.Random(1).shuffle(rows); rows = rows[:20]
W = 160; canvas = Image.new('L', (4 * W + 30, 5 * (W + 14)), 255); dr = ImageDraw.Draw(canvas)
for n, (a, b, k, ds) in enumerate(rows):
    x0, y0 = (n % 2) * (2 * W + 30), (n // 2 % 5) * (W + 14)
    if n >= 10: x0 += 0
    for t, p in enumerate((a, b)):
        canvas.paste(Image.open(p).convert('L').resize((W, W)), (x0 + t * W, y0 + 14))
    dr.text((x0 + 2, y0), f'#{n} d={k} {ds}', fill=0)
    if n == 9:
        canvas.save(out + '_a.png'); canvas = Image.new('L', canvas.size, 255); dr = ImageDraw.Draw(canvas)
canvas.save(out + '_b.png')
for n, (a, b, k, ds) in enumerate(rows): print(f'pair {n}: d={k} {os.path.basename(a)} | {os.path.basename(b)}')
