"""Random 24-image montage of given global clusters (to judge whether a big cluster is one source or a chain)."""
import sys, random, pandas as pd
from PIL import Image, ImageDraw
m = pd.read_csv(sys.argv[1]); out = sys.argv[2]
for gc in map(int, sys.argv[3:]):
    d = m[m.global_cluster == gc].sample(frac=1, random_state=0).head(24)
    W = 110; c = Image.new('L', (6 * W, 4 * (W + 12)), 255); dr = ImageDraw.Draw(c)
    for n, (p, ds) in enumerate(zip(d.path, d.dataset)):
        x, y = (n % 6) * W, (n // 6) * (W + 12)
        c.paste(Image.open(p).convert('L').resize((W - 4, W - 4)), (x, y + 12)); dr.text((x + 2, y), ds[:7], fill=0)
    c.save(f'{out}_gc{gc}.png')
