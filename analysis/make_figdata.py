"""Data behind the image-based figures (Fig. 1(a)-(c), Supplementary Figs. S3, S5-S7); the plots are drawn from these files.

    CAUSTD_OUT=<out_dir> python analysis/make_figdata.py [--out runs/figure_data]

Needs the datasets, the trained runs of <out_dir> and the --save-model re-run of Caus-TD on PCOSGen fold 0 seed 0
in <out_dir>_extra/runs. Writes to <out>/ :
  F3_shortcut_stats.csv     per image: dataset, label, file size, brightness, black fraction, width, height
  F4_external_by_method.csv per method x dev dataset: external/test bacc & AUC mean/std (within protocol, main runs)
  F6_tsne.csv               t-SNE coords of F_cau / F_con (Caus-TD) and pooled feature (Supervised), PCOSGen fold 0
                            seed 0, test fold + OvUS-301, with label, source and brightness
  F7_adis_ssim.csv + F7_adis_grid.png   SSIM of every synthetic sample (PCOSGen fold 0) + source/synthetic grid
  F11_attention_*.png       Caus-TD attention overlays (correct / incorrect test cases)
Run on one GPU node with 1 GPU."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from caustd import data as D
from caustd import evaluate as E
from caustd.models.cats import CaTSNet
from caustd.utils import load_cfg, out_dir

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='runs/figure_data')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SCR = os.path.expandvars('$CAUSTD_OUT')
dev = torch.device('cuda')

# ---------------- F3: shortcut statistics (raw files)
man = pd.read_csv(f'{SCR}/manifest.csv')
rows = []
for p, ds, lab in zip(man.path, man.dataset, man.label):
    im = Image.open(p); g = np.asarray(im.convert('L'), dtype=np.float32)
    rows.append(dict(dataset=ds, label=int(lab), file_kb=os.path.getsize(p) / 1024, brightness=g.mean(),
                     black_fraction=(g < 10).mean(), width=im.size[0], height=im.size[1]))
pd.DataFrame(rows).to_csv(f'{a.out}/F3_shortcut_stats.csv', index=False)
print('F3 done', flush=True)

# ---------------- F4: compact per-method results
R = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'all_runs.csv')); R['tag'] = R.tag.fillna('')
main = R[(R.protocol == 'within') & ((R.tag == '') | (R.tag == 'sel'))].copy()
main['method_name'] = main.method + main.tag.map(lambda t: f'_{t}' if t else '')
agg = main.groupby(['dataset', 'method_name']).agg(
    n=('test_bacc', 'size'), test_bacc_mean=('test_bacc', 'mean'), test_bacc_std=('test_bacc', 'std'),
    test_auc_mean=('test_auc', 'mean'), test_auc_std=('test_auc', 'std'),
    ext_bacc_mean=('external_bacc', 'mean'), ext_bacc_std=('external_bacc', 'std'),
    ext_auc_mean=('external_auc', 'mean'), ext_auc_std=('external_auc', 'std')).reset_index()
agg.to_csv(f'{a.out}/F4_external_by_method.csv', index=False)
print('F4 done', flush=True)

# ---------------- F6: t-SNE + F11: attention
cfg = load_cfg('configs/data.yaml'); od = out_dir(cfg)
m2 = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(m2.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(m2, 'PCOSGen', 0, cfg, seed=0)
frame = pd.concat([S['test'].assign(split='PCOSGen test'), S['external'].assign(split='OvUS-301')])
bright = np.array([np.asarray(cache.get(p), dtype=np.float32).mean() for p in frame.path])
runs = f'{SCR}_extra/runs'
out = []
for name, causal in (('caustd', True), ('sup', False)):
    m = CaTSNet(causal=causal, pretrained=False).to(dev)
    m.load_state_dict(torch.load(f'{runs}/{name}__PCOSGen__fold0__s0/model.pt', map_location=dev)); m.eval()
    p, fc, fn = E.predict(m, frame, cache, dev, workers=4, return_feats=True)
    feats = {'F_cau' if causal else 'Supervised feature': fc}
    if fn is not None:
        feats['F_con'] = fn
    for k, f in feats.items():
        xy = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(f)
        out.append(pd.DataFrame(dict(feature=k, x=xy[:, 0], y=xy[:, 1], label=frame.label.values,
                                     split=frame.split.values, brightness=bright, prob=p, cluster=frame.global_cluster.values)))
    if causal:   # F11 attention overlays on test images
        test = S['test'].reset_index(drop=True)
        pt = E.predict(m, test, cache, dev, workers=4)
        correct = np.flatnonzero((pt >= 0.5) == test.label.values); wrong = np.flatnonzero((pt >= 0.5) != test.label.values)
        rng = np.random.default_rng(0)
        for tag, idx in (('correct', correct), ('incorrect', wrong)):
            pick = rng.choice(idx, size=min(6, len(idx)), replace=False) if len(idx) else []
            tiles = []
            for i in pick:
                img = cache.get(test.path[i]).resize((256, 256))
                x = D.to_tensor3(img, 256)[None].to(dev)
                with torch.no_grad():
                    att = m(x)['attn'].float().mean(1).reshape(1, 1, 8, 8)
                att = F.interpolate(att, size=256, mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
                att = (att - att.min()) / (att.max() - att.min() + 1e-8)
                g = np.asarray(img, dtype=np.float32) / 255
                rgb = np.stack([g, g, g], -1); heat = np.stack([att, np.zeros_like(att), 1 - att], -1)
                tiles.append(np.concatenate([rgb, 0.6 * rgb + 0.4 * heat], 0))
            if tiles:
                Image.fromarray((np.concatenate(tiles, 1) * 255).astype(np.uint8)).save(f'{a.out}/F11_attention_{tag}.png')
                pd.DataFrame(dict(path=[os.path.basename(test.path[i]) for i in pick], label=test.label.values[pick],
                                  prob=pt[pick])).to_csv(f'{a.out}/F11_attention_{tag}.csv', index=False)
pd.concat(out).to_csv(f'{a.out}/F6_tsne.csv', index=False)
print('F6/F11 done', flush=True)

# ---------------- F7: ADiS SSIM + grid
ad = f'{SCR}/adis/PCOSGen__fold0'
allf = pd.read_csv(f'{ad}/all.csv'); allf[['ssim', 'source_label']].to_csv(f'{a.out}/F7_adis_ssim.csv', index=False)
pick = allf.sample(8, random_state=0)
top = np.concatenate([np.asarray(Image.open(s).convert('L').resize((128, 128))) for s in pick.source], 1)
bot = np.concatenate([np.asarray(Image.open(s).convert('L').resize((128, 128))) for s in pick.path], 1)
Image.fromarray(np.concatenate([top, bot], 0)).save(f'{a.out}/F7_adis_grid.png')
pick[['ssim', 'source_label']].to_csv(f'{a.out}/F7_adis_grid_ssim.csv', index=False)
print('F7 done', flush=True)
