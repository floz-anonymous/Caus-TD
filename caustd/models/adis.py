"""ADiS denoiser (Sec. III-C): low-resolution-conditioned encoder-decoder with Cross-Resolution Attention.

  phi_d = Res(u_low)                                    (Eq. 7a, low-res branch, separate weights)
  phi_u = Res(u_t, t_e) + Up(phi_d)                     (Eq. 7b, noisy branch + upsampled low-res features)
  encoder downsamples both branches by r  -> phi~_u, phi~_d (same spatial size)
  J x CRA: phi~_u <- phi~_u + softmax(Q K^T / sqrt d) V,  Q from phi~_u, K,V from phi~_d   (Eqs. 8-9)
  decoder: Res(phi~_u, t_e) -> pixel-shuffle upsampling by r -> eps_theta                  (Eq. 10)
Output resolution = input resolution of u_t (checked in tests)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        e = t.float()[:, None] * f[None]
        return self.mlp(torch.cat([e.sin(), e.cos()], 1))


class Res(nn.Module):
    def __init__(self, cin, cout, tdim=None, stride=1):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, stride, 1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.t = nn.Linear(tdim, cout) if tdim else None
        self.skip = nn.Conv2d(cin, cout, 1, stride) if (cin != cout or stride != 1) else nn.Identity()

    def forward(self, x, te=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class CRA(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(c), nn.LayerNorm(c)
        self.att = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, u, d):
        b, c, h, w = u.shape
        q, kv = u.flatten(2).transpose(1, 2), d.flatten(2).transpose(1, 2)
        q = q + self.att(self.nq(q), self.nk(kv), self.nk(kv), need_weights=False)[0]
        q = q + self.ff(q)
        return q.transpose(1, 2).reshape(b, c, h, w)


class ADiSNet(nn.Module):
    def __init__(self, in_ch=1, base=128, r=4, cra_blocks=3, heads=8, full_skip=False):
        super().__init__()
        self.full_skip = full_skip   # DIAGNOSTIC option (default off = method as described in the paper)
        assert r in (2, 4, 8)
        n_down = int(math.log2(r))
        tdim = base * 4
        self.temb = TimeEmb(base)
        self.stem_u, self.stem_d = nn.Conv2d(in_ch, base, 3, 1, 1), nn.Conv2d(in_ch, base, 3, 1, 1)
        self.res_u, self.res_d = Res(base, base, tdim), Res(base, base)
        # encoder: u branch downsampled by r, d branch (half resolution) by r/2 -> same size
        self.down_u = nn.ModuleList(Res(base, base, tdim, stride=2) for _ in range(n_down))
        self.down_d = nn.ModuleList(Res(base, base, stride=2) for _ in range(n_down - 1))
        self.cra = nn.ModuleList(CRA(base, heads) for _ in range(cra_blocks))
        self.mid = Res(base, base, tdim)
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(base, base * 4, 3, 1, 1), nn.PixelShuffle(2))
                                for _ in range(n_down))
        self.up_res = nn.ModuleList(Res(base, base, tdim) for _ in range(n_down))
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, in_ch, 3, 1, 1))
        if full_skip:
            self.skip_fuse = Res(2 * base, base, tdim)

    def forward(self, u_t, t, u_low):
        te = self.temb(t)
        phi_d = self.res_d(self.stem_d(u_low))                                   # Eq. 7a
        phi_u = self.res_u(self.stem_u(u_t), te) + F.interpolate(phi_d, size=u_t.shape[-2:], mode='bilinear',
                                                                 align_corners=False)   # Eq. 7b
        phi_full = phi_u
        for blk in self.down_u:
            phi_u = blk(phi_u, te)
        for blk in self.down_d:
            phi_d = blk(phi_d)
        for blk in self.cra:                                                     # Eqs. 8-9
            phi_u = blk(phi_u, phi_d)
        h = self.mid(phi_u, te)
        for up, res in zip(self.up, self.up_res):                                # Eq. 10
            h = res(up(h), te)
        if self.full_skip:
            h = self.skip_fuse(torch.cat([h, phi_full], 1), te)
        return self.out(h)


# ------------------------------------------------------------------ DDPM schedule + DDIM sampler
class Diffusion:
    def __init__(self, T=1000, beta1=1e-4, betaT=0.02, device='cpu', pred='x0'):
        self.T, self.pred = T, pred   # 'x0': the denoiser predicts the clean image (paper, Eq. 4); 'eps': noise (Suppl. S8)
        self.betas = torch.linspace(beta1, betaT, T, device=device)
        self.abar = torch.cumprod(1 - self.betas, 0)

    def q_sample(self, u0, t, eps):
        ab = self.abar[t][:, None, None, None]
        return ab.sqrt() * u0 + (1 - ab).sqrt() * eps

    def loss(self, model, u0, u_low):
        t = torch.randint(0, self.T, (u0.shape[0],), device=u0.device)
        eps = torch.randn_like(u0)
        target = eps if self.pred == 'eps' else u0
        return F.mse_loss(model(self.q_sample(u0, t, eps), t, u_low), target)      # Eq. 6

    @torch.no_grad()
    def sample(self, model, u_low, out_size, steps=50):
        b = u_low.shape[0]
        x = torch.randn(b, u_low.shape[1], out_size, out_size, device=u_low.device)
        ts = torch.linspace(self.T - 1, 0, steps, device=u_low.device).long()
        for i, t in enumerate(ts):
            tt = torch.full((b,), int(t), device=u_low.device, dtype=torch.long)
            o = model(x, tt, u_low).float()
            ab = self.abar[t]
            ab_prev = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            if self.pred == 'eps':
                eps = o
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            else:
                x0 = o.clamp(-1, 1)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps                 # DDIM (eta = 0)
        return x
