"""DiffAug (Zhang, Gangopadhyay, Chang, Soni, ML4H 2023, PMLR 225:664-676), re-implemented per
the original paper. Generator = SinDDM (Kulikov et al., ICML 2023), ported from the official code
(github.com/fallenshock/SinDDM: create_img_scales, cosine_beta_schedule, SinDDMNet(dim=160, multiscale=True),
MultiScaleGaussianDiffusion p_losses / p_sample with re-blurring, MultiscaleTrainer).

Pipeline (inside pretrain(), labeled split of this fold ONLY, never unlabeled / val / test):
  1. augmented class = minority class of the labeled split (both classes if majority/minority < 1.2, declared
     deviation); K = 8 seed images per augmented class, drawn with a fixed per-fold/seed RNG;
  2. one single-image SinDDM per seed image: 288-px cached grayscale image replicated to RGB, auto_scale=50000
     (-> 223x223), LANCZOS pyramid with scale_factor 1.411 (-> 5 scales 55..223), rescale losses exactly as the
     official code (incl. its uint8 subtraction), cosine schedule T=100, gamma = clip(sigma_t / L_s, 0, 1),
     t*_s = argmax(sigma_t > L_{s-1}), train_full_t; eps-prediction L1 loss; batch 32 copies of the image at one
     uniformly drawn scale, per-item t; Adam lr 1e-3, MultiStep x0.5 at [20,40,70,80,90,110]k scaled by
     steps/120k; EMA 0.995 (start 2,000 and every 10 steps, both scaled by steps/120k, update interval >= 1);
  3. sampling with the EMA net: scale 0 = ancestral DDPM from pure noise (100 steps, clip x0); scales >= 1 =
     bilinear upsample, q_sample to t*_s, reverse t*_s-1..0 with re-blurring (gamma clamped to [0, .55], omega = 0);
     32 samples per generator, labelled with the seed image's class, channels averaged to grayscale, saved as PNG
     under <od>/diffaug/<dataset>__<fold>__s<seed>/ (reused when the labeled split and generator config match);
  4. classifier on real labeled + synthetic images, uniform sampling over the union, the paper's "regular"
     augmentation (rotation <= 10 deg, translation <= 10%, horizontal + vertical flips), plain CE.
DEVIATIONS: generator steps reduced from 120,000 to `gen_steps` (default 10,000 = 1/12 of the paper; budget ~30-40 GPU-min per
harness run on one H200; lr milestones / EMA start / EMA interval scaled by the same factor); generator trained under
bf16 autocast (paper fp32) for speed (gen_amp=0 restores fp32); the shared classifier (frozen ImageNet ResNet-101 body
+ 1x1 reduction + linear head, AdamW 3e-4 / cosine, 3,000 iterations, batch 16, validation selection) replaces
POCOVID-Net (VGG-16, 40 epochs, batch 8)."""
import copy, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from caustd import data as D
from .base import Method, Encoder, register


# ===================================================================== SinDDM (port of the official code)
def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    ac = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    ac = ac / ac[0]
    return np.clip(1 - (ac[1:] / ac[:-1]), 0, 0.999)


def create_img_scales(img, scale_factor=1.411, auto_scale=50000):
    """img: PIL RGB. Returns sizes (w,h), downscaled PIL images, bilinear recon images, rescale losses, n_scales."""
    image_size = img.size
    scaler = np.sqrt((image_size[0] * image_size[1]) / auto_scale)
    if scaler > 1:
        image_size = (int(image_size[0] / scaler), int(image_size[1] / scaler))
    s_dim, l_dim = min(image_size), max(image_size)
    small_val = min(55, max(42, int(round(np.sqrt(3110 * s_dim / l_dim)))))
    n_scales = int(round(np.log(s_dim / small_val) / np.log(scale_factor)) + 1)
    scale_factor = np.exp(np.log(s_dim / small_val) / (n_scales - 1))
    sizes, down, recon, losses = [], [], [], []
    for i in range(n_scales):
        cs = (int(round(image_size[0] / scale_factor ** (n_scales - i - 1))),
              int(round(image_size[1] / scale_factor ** (n_scales - i - 1))))
        down.append(img.resize(cs, Image.LANCZOS)); sizes.append(cs)
    for i in range(n_scales - 1):
        r = down[i].resize(sizes[i + 1], Image.BILINEAR)
        recon.append(r)
        # official code: np.subtract on two uint8 PIL images (wraps around), L2 norm / numel
        losses.append(np.linalg.norm(np.subtract(np.asarray(down[i + 1]), np.asarray(r))) / np.asarray(r).size)
    return sizes, down, recon, losses, n_scales


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        e = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
        e = x.float()[:, None] * e[None]
        return torch.cat((e.sin(), e.cos()), -1)


class SinDDMConvBlock(nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(time_emb_dim, time_emb_dim))
        self.time_reshape = nn.Conv2d(time_emb_dim, dim, 1)
        self.ds_conv = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.net = nn.Sequential(nn.Conv2d(dim, dim_out, 3, padding=1), nn.GELU(), nn.Conv2d(dim_out, dim_out, 3, padding=1))
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, emb):
        h = self.ds_conv(x) + self.time_reshape(self.mlp(emb)[:, :, None, None])
        return self.net(h) + self.res_conv(x)


class SinDDMNet(nn.Module):
    """multiscale=True path: joint sinusoidal (t, s) embedding -> MLP -> 32-d condition for every block."""
    def __init__(self, dim=160, channels=3):
        super().__init__()
        td = 32
        self.emb_t, self.emb_s = SinusoidalPosEmb(td), SinusoidalPosEmb(td)
        self.time_mlp = nn.Sequential(nn.Linear(td * 2, td * 4), nn.GELU(), nn.Linear(td * 4, td))
        h = dim // 2
        self.l1 = SinDDMConvBlock(channels, h, td)
        self.l2 = SinDDMConvBlock(h, dim, td)
        self.l3 = SinDDMConvBlock(dim, dim, td)
        self.l4 = SinDDMConvBlock(dim, h, td)
        self.final_conv = nn.Conv2d(h, channels, 1)

    def forward(self, x, t, s):
        st = torch.full_like(t, int(s)).float()
        c = self.time_mlp(torch.cat((self.emb_t(t), self.emb_s(st)), 1))
        for l in (self.l1, self.l2, self.l3, self.l4):
            x = l(x, c)
        return self.final_conv(x)


class SinDDM:
    """Single-image multi-scale diffusion: schedules, training (p_losses) and re-blurring sampler."""
    def __init__(self, pil_rgb, dev, T_=100, scale_factor=1.411, auto_scale=50000, loss_factor=1.0):
        self.dev, self.T = dev, T_
        sizes, down, recon, losses, self.N = create_img_scales(pil_rgb, scale_factor, auto_scale)
        self.sizes = [(s[1], s[0]) for s in sizes]                                  # (h, w)
        tt = lambda im: torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(dev)
        self.x = [tt(im) for im in down]                                            # x^s, [-1, 1]
        self.xb = [None] + [tt(im) for im in recon]                                 # blurry x~^s (s >= 1)
        b = cosine_beta_schedule(T_)
        ac = np.cumprod(1 - b); acp = np.append(1., ac[:-1])
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
        self.ac, self.sqrt_ac, self.sqrt_1mac = f(ac), f(np.sqrt(ac)), f(np.sqrt(1 - ac))
        self.sqrt_recip_ac, self.sqrt_recipm1_ac = f(np.sqrt(1 / ac)), f(np.sqrt(1 / ac - 1))
        pv = b * (1 - acp) / (1 - ac)
        self.post_logvar = f(np.log(np.maximum(pv, 1e-20)))
        self.c1, self.c2 = f(b * np.sqrt(acp) / (1 - ac)), f((1 - acp) * np.sqrt(1 - b) / (1 - ac))
        sig = np.sqrt(1 - ac) / np.sqrt(ac)
        self.t_ideal = [T_] + [int(np.argmax(sig > loss_factor * losses[i])) for i in range(self.N - 1)]
        self.gammas = f(np.stack([np.clip(sig / (loss_factor * losses[i]), 0, 1) for i in range(self.N - 1)])
                        if self.N > 1 else np.zeros((0, T_)))
        self.losses = losses

    @staticmethod
    def ex(a, t):
        return a[t][:, None, None, None]

    def loss(self, net, s, bs):
        x0 = self.x[s].expand(bs, -1, -1, -1)
        t = torch.randint(0, self.T, (bs,), device=self.dev)                        # train_full_t
        if s > 0:
            g = self.ex(self.gammas[s - 1], t)
            x0 = g * self.xb[s].expand(bs, -1, -1, -1) + (1 - g) * x0              # mix blurred and orig
        noise = torch.randn_like(x0)
        xt = self.ex(self.sqrt_ac, t) * x0 + self.ex(self.sqrt_1mac, t) * noise
        return (noise - net(xt, t, s).float()).abs().mean()

    @torch.no_grad()
    def sample(self, net, n):
        h, w = self.sizes[0]
        x = torch.randn(n, 3, h, w, device=self.dev)
        for i in reversed(range(self.T)):                                           # scale 0: ancestral DDPM
            t = torch.full((n,), i, device=self.dev, dtype=torch.long)
            eps = net(x, t, 0).float()
            x0 = (self.ex(self.sqrt_recip_ac, t) * x - self.ex(self.sqrt_recipm1_ac, t) * eps).clamp(-1, 1)
            mean = self.ex(self.c1, t) * x0 + self.ex(self.c2, t) * x
            x = mean + (float(i > 0) * (0.5 * self.ex(self.post_logvar, t)).exp() * torch.randn_like(x))
        for s in range(1, self.N):
            prev = F.interpolate(x, size=self.sizes[s], mode='bilinear')
            tot = self.t_ideal[s]
            tq = torch.full((n,), tot, device=self.dev, dtype=torch.long).clamp(max=self.T - 1)
            x = self.ex(self.sqrt_ac, tq) * prev + self.ex(self.sqrt_1mac, tq) * torch.randn_like(prev)
            g = self.gammas[s - 1].clamp(0, 0.55)
            for i in reversed(range(0, tot)):
                t = torch.full((n,), i, device=self.dev, dtype=torch.long)
                eps = net(x, t, s).float()
                x_ddpm = self.ex(self.sqrt_recip_ac, t) * x - self.ex(self.sqrt_recipm1_ac, t) * eps
                x_rec = (x_ddpm - g[i] * prev) / (1 - g[i])                          # remove the blurry part
                x_t_mix = x_ddpm.clamp(-1, 1)
                if i > 0:
                    x_tm1 = (g[i - 1] * prev + (1 - g[i - 1]) * x_rec).clamp(-1, 1)  # re-blur to level t-1
                    x = self.sqrt_ac[i - 1] * x_tm1 + (1 - self.ac[i - 1]).sqrt() * \
                        (x - self.sqrt_ac[i] * x_t_mix) / self.sqrt_1mac[i]          # omega = 0 -> deterministic
                else:
                    x = x_rec.clamp(-1, 1)
        return x


def train_sinddm(model, net, steps, dev, bs=32, lr=1e-3, amp=True, log_every=1000):
    r = steps / 120000.
    miles = [max(1, int(round(m * 1000 * r))) for m in (20, 40, 70, 80, 90, 110)]
    ema_start, ema_every = int(round(2000 * r)), max(1, int(round(10 * r)))
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, miles, 0.5)
    for step in range(steps):
        s = int(torch.randint(0, model.N, (1,)))                                  # uniform (train_full_t)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == 'cuda'):
            loss = model.loss(net, s, bs)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % ema_every == 0:
            with torch.no_grad():
                if step < ema_start:
                    ema.load_state_dict(net.state_dict())
                else:
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.mul_(0.995).add_(pn.detach(), alpha=0.005)
        if log_every and (step + 1) % log_every == 0:
            print(f'    gen step {step+1}/{steps} loss {loss.item():.4f}', flush=True)
    return ema


# ===================================================================== classifier data
class RealSynthSet(Dataset):
    """Uniform union of real labeled (from the cache) and synthetic (PNG) images."""
    def __init__(self, frame, cache, synth, tf, out=256):
        self.items = [('c', p, int(y)) for p, y in zip(frame.path, frame.label)] + [('f', p, int(y)) for p, y in synth]
        self.cache, self.tf, self.out = cache, tf, out

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        k, p, y = self.items[i]
        img = self.cache.get(p) if k == 'c' else Image.open(p).convert('L')
        img = self.tf(img.resize((self.out, self.out), Image.BICUBIC))
        return D.to_tensor3(img, self.out), y, i


@register('diffaug')
class DiffAug(Method):
    def build(self):
        self.enc = Encoder(pretrained=not self.a.no_pretrained)
        self.head = nn.Linear(self.enc.d, 2)
        self.tf = T.Compose([T.RandomAffine(degrees=10, translate=(0.1, 0.1)),
                             T.RandomHorizontalFlip(), T.RandomVerticalFlip()])        # paper's "regular" aug
        self.synth, self.n_synthetic = [], 0

    def logits(self, x):
        return self.head(self.enc(x))

    def features(self, x):
        return self.enc(x)

    def train_step(self, it, xl, yl, unl):
        return F.cross_entropy(self.logits(xl).float(), yl), {}

    def labeled_dataset(self):
        return RealSynthSet(self.ctx['S']['labeled'], self.ctx['cache'], self.synth, self.tf)

    # ----------------------------------------------------------------- generator stage
    def pretrain(self):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if self.dev.type == 'cuda' else []):
            self._generate()

    def _generate(self):
        a, S, cache = self.a, self.ctx['S'], self.ctx['cache']
        lab = S['labeled']
        K, n_per = int(self.opt('K', 8)), int(self.opt('n_per', 32))
        cfg = dict(K=K, n_per=n_per, gen_steps=int(self.opt('gen_steps', 10000)), gen_bs=int(self.opt('gen_bs', 32)),
                   gen_lr=self.opt('gen_lr', 1e-3), gen_amp=int(self.opt('gen_amp', 1)), T=100, dim=160,
                   auto_scale=50000, scale_factor=1.411, balance_ratio=self.opt('balance_ratio', 1.2))
        cnt = lab.label.value_counts().to_dict()
        n0, n1 = cnt.get(0, 0), cnt.get(1, 0)
        if max(n0, n1) / max(1, min(n0, n1)) < cfg['balance_ratio']:
            classes = [0, 1]                                                       # declared deviation (balanced)
        else:
            classes = [0 if n0 < n1 else 1]
        rng = np.random.RandomState(3000 + a.seed + 17 * max(a.fold, 0))
        seeds = []
        for c in classes:
            pool = sorted(lab.path[lab.label == c].tolist())
            pick = rng.choice(len(pool), size=min(K, len(pool)), replace=False)
            seeds += [(pool[j], c) for j in sorted(pick)]
        key = dict(cfg=cfg, seeds=seeds,
                   labeled=hashlib.md5('\n'.join(sorted(lab.path)).encode()).hexdigest())
        gdir = os.path.join(self.ctx['od'], 'diffaug', f'{a.dataset}__{self.ctx["fold_name"]}__s{a.seed}')
        os.makedirs(gdir, exist_ok=True)
        meta_p = os.path.join(gdir, 'meta.json')
        files = [(os.path.join(gdir, f'g{k:02d}_c{c}_{j:02d}.png'), c) for k, (_, c) in enumerate(seeds)
                 for j in range(n_per)]
        if os.path.exists(meta_p):
            meta = json.load(open(meta_p))
            if meta.get('key') == json.loads(json.dumps(key)) and all(os.path.exists(f) for f, _ in files):
                self.synth, self.n_synthetic = files, len(files)
                print(f'DiffAug: reusing {len(files)} cached synthetic images from {gdir} '
                      f'(generator cost {meta.get("gen_minutes", float("nan")):.1f} min when built)', flush=True)
                return
        for f in os.listdir(gdir):                                                 # stale config -> rebuild
            if f.endswith('.png') or f == 'meta.json':
                os.remove(os.path.join(gdir, f))
        print(f'DiffAug: labeled counts {cnt}, augmenting class(es) {classes}, {len(seeds)} SinDDMs x '
              f'{cfg["gen_steps"]} steps, {n_per} samples each -> {gdir}', flush=True)
        t0, info = time.time(), []
        for k, (p, c) in enumerate(seeds):
            torch.manual_seed(10000 + 100 * (a.seed + 17 * max(a.fold, 0)) + k)
            model = SinDDM(cache.get(p).convert('RGB'), self.dev, cfg['T'], cfg['scale_factor'], cfg['auto_scale'])
            net = SinDDMNet(cfg['dim']).to(self.dev).to(memory_format=torch.channels_last)
            tk = time.time()
            ema = train_sinddm(model, net, cfg['gen_steps'], self.dev, cfg['gen_bs'], cfg['gen_lr'],
                               bool(cfg['gen_amp']), log_every=max(1000, cfg['gen_steps'] // 4))
            ttrain = time.time() - tk
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=bool(cfg['gen_amp']) and self.dev.type == 'cuda'):
                xs = model.sample(ema, n_per)
            g = ((xs.float().mean(1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()   # collapse to gray
            for j in range(n_per):
                Image.fromarray(g[j]).save(files[k * n_per + j][0])
            info.append(dict(seed=p, label=c, sizes=model.sizes, t_ideal=model.t_ideal,
                             rescale_losses=[float(v) for v in model.losses], train_s=ttrain,
                             sample_s=time.time() - tk - ttrain))
            print(f'  SinDDM {k+1}/{len(seeds)} (class {c}): scales {[s[0] for s in model.sizes]}, t* '
                  f'{model.t_ideal[1:]}, train {ttrain/60:.2f} min, sample {(time.time()-tk-ttrain)/60:.2f} min',
                  flush=True)
            del model, net, ema
        gm = (time.time() - t0) / 60
        json.dump(dict(key=key, gen_minutes=gm, generators=info), open(meta_p, 'w'), indent=1)
        self.synth, self.n_synthetic = files, len(files)
        print(f'DiffAug: generated {len(files)} synthetic images in {gm:.1f} min', flush=True)
