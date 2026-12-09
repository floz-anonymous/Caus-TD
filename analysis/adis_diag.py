"""ADiS diagnosis: SSIM sanity checks, sample quality vs steps, montage (source | low-res up | sample)."""
import os, sys, importlib.util, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from caustd import data as D
from caustd.models.adis import ADiSNet, Diffusion
from caustd.utils import load_cfg
cfg = load_cfg(sys.argv[1]); wdir = sys.argv[2]; out_png = sys.argv[3]
od = os.path.expandvars(cfg['out_dir'])
man = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(man.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(man, 'PCOSGen', 0, cfg, seed=0, protocol='within')
paths = S['train_all'].drop_duplicates('global_cluster').path.tolist()[:16]
dev = torch.device('cuda')
def to_t(img, size):
    return torch.from_numpy(np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float32) / 127.5 - 1)[None]
def ssim(x, y, win=11, sigma=1.5):
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None]
    mx, my = F.conv2d(x, k), F.conv2d(y, k)
    sxx, syy, sxy = F.conv2d(x*x, k)-mx**2, F.conv2d(y*y, k)-my**2, F.conv2d(x*y, k)-mx*my
    return (((2*mx*my+1e-4)*(2*sxy+9e-4))/((mx**2+my**2+1e-4)*(sxx+syy+9e-4))).mean((1,2,3))
lo = torch.stack([to_t(cache.get(p), 64) for p in paths]).to(dev)
ref = torch.stack([to_t(cache.get(p), 128) for p in paths]).to(dev)
up = F.interpolate(lo, size=128, mode='bicubic', align_corners=False).clamp(-1, 1)
print('SSIM ref vs ref       :', ssim((ref+1)/2, (ref+1)/2).mean().item())
print('SSIM bicubic(low) vs ref:', ssim((up+1)/2, (ref+1)/2).mean().item())
print('SSIM noise vs ref     :', ssim((torch.rand_like(ref)), (ref+1)/2).mean().item())
m = ADiSNet(1, 128, 4, 3).to(dev); m.load_state_dict(torch.load(os.path.join(wdir, 'model.pt'), map_location=dev)); m.eval()
diff = Diffusion(device=dev)
# denoising check at fixed t: how well is eps predicted?
with torch.no_grad():
    for t in (10, 100, 500, 900):
        eps = torch.randn_like(ref); tt = torch.full((len(ref),), t, device=dev)
        xt = diff.q_sample(ref, tt, eps); pe = m(xt, tt, lo).float()
        ab = diff.abar[t]; x0 = ((xt - (1-ab).sqrt()*pe)/ab.sqrt()).clamp(-1,1)
        print(f't={t:3d} eps-MSE {F.mse_loss(pe, eps).item():.4f}  x0-hat SSIM {ssim((x0+1)/2,(ref+1)/2).mean().item():.3f}')
    rows = [ref, up]
    for steps in (50, 250):
        torch.manual_seed(0); s = diff.sample(m, lo, 128, steps).float().clamp(-1, 1)
        print(f'sample steps={steps}: SSIM {ssim((s+1)/2,(ref+1)/2).mean().item():.3f}  std {s.std().item():.3f} (ref std {ref.std().item():.3f})')
        rows.append(s)
grid = torch.cat([torch.cat(list(r[:8, 0]), 1) for r in rows], 0)
Image.fromarray(((grid.cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)).save(out_png)
print('rows: source | bicubic(low) | sample50 | sample250 ->', out_png)
