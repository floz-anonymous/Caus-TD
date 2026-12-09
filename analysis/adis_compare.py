"""Compare ADiS variants: SSIM stats + keep-rate under candidate bands; montage (source row / sample row)."""
import sys, os, json, numpy as np, pandas as pd
from PIL import Image
rows = []
for d in sys.argv[2:]:
    s = json.load(open(os.path.join(d, 'stats.json'))); a = pd.read_csv(os.path.join(d, 'all.csv'))
    q = s['ssim_quantiles']
    print(f"{os.path.basename(os.path.dirname(os.path.dirname(d)))}: mean {s['ssim_mean']:.3f} q05 {q['0.05']:.3f} q50 {q['0.5']:.3f} q95 {q['0.95']:.3f} | "
          + ' '.join(f"keep[{lo},{hi}]={((a.ssim>=lo)&(a.ssim<=hi)).mean()*100:.0f}%" for lo, hi in ((0.8,0.97),(0.7,0.97),(0.6,0.97))))
    src = [np.asarray(Image.open(p).convert('L').resize((128, 128))) for p in a.source[:8]] if not rows else None
    if src: rows.append(np.concatenate(src, 1))
    rows.append(np.concatenate([np.asarray(Image.open(p)) for p in a.path[:8]], 1))
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1]); print('montage rows: source, then one row per variant ->', sys.argv[1])
