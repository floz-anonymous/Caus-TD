#!/usr/bin/env python3
"""Stage 2: train ADiS on the TRAINING clusters of one fold, generate synthetic images conditioned on those
same training images, and filter them with SSIM against their own source image.

Leakage control: the test fold, the validation subset and OvUS-301 are never seen here.
Outputs <out>/adis/<dataset>__<fold>/{model.pt, syn/*.png, all.csv, kept.csv, stats.json}"""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from caustd import data as D
from caustd.models.adis import ADiSNet, Diffusion
from caustd.utils import device, load_cfg, out_dir, save_json, seed_all

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--dataset', default='PCOSGen')
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--protocol', default='within', choices=['within', 'cross'])
ap.add_argument('--out-size', type=int, default=128)
ap.add_argument('--low-size', type=int, default=64)
ap.add_argument('--epochs', type=int, default=400)
ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--base', type=int, default=128)
ap.add_argument('--r', type=int, default=4)
ap.add_argument('--cra-blocks', type=int, default=3)
ap.add_argument('--steps', type=int, default=50, help='DDIM sampling steps')
ap.add_argument('--per-image', type=int, default=1, help='synthetic samples per training image')
ap.add_argument('--ssim-min', type=float, default=0.80)
ap.add_argument('--ssim-max', type=float, default=0.97, help='reject near-copies of the source image')
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--adis-tag', default='', help='suffix of the output folder (architecture ablation)')
ap.add_argument('--full-skip', action='store_true', help='U-Net-style variant with a full-resolution skip (Table S15; not the method)')
ap.add_argument('--pred', default='x0', choices=['x0', 'eps'], help='prediction target (paper: x0; eps = comparison in Supplementary S8)')
a = ap.parse_args()

cfg = load_cfg(a.config)
seed_all(a.seed)
dev = device()
od = out_dir(cfg)
fold_name = f'fold{a.fold}' if a.protocol == 'within' else 'cross'
wdir = out_dir(cfg, 'adis', f'{a.dataset}__{fold_name}{a.adis_tag}')
if os.path.exists(os.path.join(wdir, 'kept.csv')):
    print('[skip] done'); sys.exit(0)
man = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(man.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(man, a.dataset, a.fold, cfg, seed=0, protocol=a.protocol)
train = S['train_all']                      # labeled + unlabeled training clusters (no val, no test)
print(f'ADiS {a.dataset} {fold_name}: {len(train)} training images')


def to_t(img, size):
    arr = np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(arr)[None]


class DS(Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        img = cache.get(self.p[i])
        if np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return to_t(img, a.out_size), to_t(img, a.low_size)


model = ADiSNet(1, a.base, a.r, a.cra_blocks, full_skip=a.full_skip).to(dev)
diff = Diffusion(device=dev, pred=a.pred)
mpath = os.path.join(wdir, 'model.pt')
amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')
if not os.path.exists(mpath):
    dl = DataLoader(DS(train.path.tolist()), batch_size=min(a.bs, len(train)), shuffle=True, drop_last=True,
                    num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    total = a.epochs * len(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.01)
    warm = min(500, total // 10 + 1)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        for hi, lo in dl:
            with torch.autocast(**amp):
                loss = diff.loss(model, hi.to(dev), lo.to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); step += 1
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f'epoch {ep+1}/{a.epochs} loss {loss.item():.4f} {(time.time()-t0)/60:.1f} min', flush=True)
    torch.save(model.state_dict(), mpath)
else:
    model.load_state_dict(torch.load(mpath, map_location=dev))
model.eval()


# ---------------------------------------------------------------- SSIM (gaussian window, data range [0,1])
def ssim(x, y, win=11, sigma=1.5):
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :])[None, None]
    mu_x, mu_y = F.conv2d(x, k), F.conv2d(y, k)
    sxx = F.conv2d(x * x, k) - mu_x ** 2
    syy = F.conv2d(y * y, k) - mu_y ** 2
    sxy = F.conv2d(x * y, k) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.mean((1, 2, 3))


sdir = os.path.join(wdir, 'syn'); os.makedirs(sdir, exist_ok=True)
rows = []
paths = [p for p in train.path.tolist() for _ in range(a.per_image)]
labels = {p: l for p, l in zip(train.path, train.label)}
bs = 128
with torch.no_grad():
    for s in range(0, len(paths), bs):
        chunk = paths[s:s + bs]
        lo = torch.stack([to_t(cache.get(p), a.low_size) for p in chunk]).to(dev)
        ref = torch.stack([to_t(cache.get(p), a.out_size) for p in chunk]).to(dev)
        with torch.autocast(**amp):
            out = diff.sample(model, lo, a.out_size, a.steps)
        out = out.float().clamp(-1, 1)
        sc = ssim((out + 1) / 2, (ref + 1) / 2).cpu().numpy()
        imgs = ((out + 1) * 127.5).round().byte().cpu().numpy()[:, 0]
        for j, p in enumerate(chunk):
            fn = os.path.join(sdir, f'{s + j:06d}.png')
            Image.fromarray(imgs[j]).save(fn)
            rows.append(dict(path=fn, source=p, source_label=labels[p], ssim=float(sc[j])))
        print(f'sampled {min(s + bs, len(paths))}/{len(paths)}', flush=True)

allf = pd.DataFrame(rows)
kept = allf[(allf.ssim >= a.ssim_min) & (allf.ssim <= a.ssim_max)]
allf.to_csv(os.path.join(wdir, 'all.csv'), index=False)
kept.to_csv(os.path.join(wdir, 'kept.csv'), index=False)
save_json(dict(n_train=len(train), n_generated=len(allf), n_kept=len(kept),
               n_rejected_low=int((allf.ssim < a.ssim_min).sum()), n_rejected_copy=int((allf.ssim > a.ssim_max).sum()),
               ssim_mean=float(allf.ssim.mean()), ssim_std=float(allf.ssim.std()),
               ssim_quantiles={str(q): float(allf.ssim.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
               args=vars(a)), os.path.join(wdir, 'stats.json'))
print(f'kept {len(kept)}/{len(allf)}  (ssim mean {allf.ssim.mean():.3f})')
