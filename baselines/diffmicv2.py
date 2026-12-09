"""DiffMIC-v2 (Yang, Fu, Aviles-Rivero, Xing, Zhu, IEEE TMI 44(5):2244-2255, 2025), re-implemented from the PAPER
(Sec. III, Alg. 1-2, Sec. IV-B) with the official code (github.com/scott-yjyang/DiffMICv2) used where the paper is silent.
Item-by-item check: the original paper.

DCG (Sec. III-C1, Eqs. 2-3): ResNet-18 global CAM net (prior y_g = mean CAM response) + greedy top-K ROI crops (K=6,
32 px) + ResNet-18 local net with gated-attention MIL (prior y_l); pre-trained with CE on BOTH the global and the local
prediction, Adam lr 2e-4, 100 epochs (Sec. IV-B), then frozen. Dense guidance map (Eqs. 4-5) interpolates the prior
PROBABILITY vectors (softmax; the code uses raw logits, --opt prior=logits) over an Np x Np grid (Np=6).
Image feature prior F = sum Q (.) [F_raw, F_roi^1..K] (Eq. 6; Q softmax-normalised per channel as in the code).
Heterologous diffusion (Eq. 7, Alg. 1): independent timestep per grid point, linear beta 1e-4..0.02, T=1000; denoiser =
the official ConditionalModel (1x1 conditional convs, H=6144, per-point timestep embeddings). Loss: plain eps-MSE
(Eq. 9; the official code's focal weighting is available as --opt focal=1). Inference (Alg. 2): y_T ~ N(0, I), 10-step
DDIM (eta 0, clip_sample, leading spacing 900..0, final alpha 1), mean over the grid. Adam 1e-3 -> 1e-5 cosine.
Declared deviations (shared protocol): the raw-image and ROI encoders of F are the shared frozen ImageNet ResNet-101 body
+ trainable projections (paper: trainable EfficientSAM ViT-S / ResNet-18); 256-px inputs (8x8 CAM, 32-px crop = 1 CAM
cell); DCG pre-training on the labeled split at batch 16; 3,000 diffusion iterations at batch 16; validation selection."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from caustd import data as D
from .base import Method, Encoder, register


def resnet18_trunk():
    r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    return nn.Sequential(*list(r.children())[:-2])


class DCG(nn.Module):
    """Dual-granularity conditional guidance (GMIC-style): global prior y_g, local prior y_l, ROI patches."""
    def __init__(self, n_cls=2, K=6, crop=32):
        super().__init__()
        self.K, self.crop = K, crop
        self.g_trunk = resnet18_trunk()
        self.g_head = nn.Conv2d(512, n_cls, 1, bias=False)
        self.l_trunk = resnet18_trunk()
        self.U = nn.Linear(512, 128, bias=False); self.V = nn.Linear(512, 128, bias=False)
        self.w = nn.Linear(128, 1, bias=False)
        self.l_head = nn.Linear(512, n_cls, bias=False)

    def forward(self, x):
        B = x.shape[0]
        A = self.g_head(self.g_trunk(x))                         # B x C x h x w CAM (h=w=8 for 256 px)
        y_g = A.mean((2, 3))                                     # top-t% mean with t=100% = GAP
        h, w = A.shape[-2:]
        with torch.no_grad():                                    # greedy ROI retrieval (window = 1 cell -> top-K)
            mn = A.flatten(2).min(-1)[0][..., None, None]; mx = A.flatten(2).max(-1)[0][..., None, None]
            sal = ((A - mn) / (mx - mn + 1e-8)).sum(1).flatten(1)  # B x (h*w)
            idx = sal.topk(self.K, dim=1).indices                # B x K
        cell = x.shape[-1] // w                                  # 32 px
        img = x[:, 0]                                            # channel 0 (channels are identical)
        tiles = img.unfold(1, cell, cell).unfold(2, cell, cell)  # B x h x w x cell x cell
        tiles = tiles.reshape(B, h * w, cell, cell)
        patches = torch.gather(tiles, 1, idx[..., None, None].expand(-1, -1, cell, cell))   # B x K x 32 x 32
        hk = self.l_trunk(patches.reshape(B * self.K, 1, cell, cell).expand(-1, 3, -1, -1)).mean((2, 3))
        hk = hk.reshape(B, self.K, 512)
        att = torch.softmax(self.w(torch.sigmoid(self.U(hk)) * torch.tanh(self.V(hk))), dim=1)   # B x K x 1
        z = (att * hk).sum(1)
        y_l = self.l_head(z)
        return 0.5 * (y_g + y_l), y_g, y_l, patches


class CondConv(nn.Module):
    """1x1 conv whose output is scaled by a per-cell timestep embedding (ConditionalConv2d)."""
    def __init__(self, cin, cout, n_steps=1001):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1)
        self.emb = nn.Embedding(n_steps, cout); self.emb.weight.data.uniform_()

    def forward(self, x, t):                                     # t: B x K x K (long)
        return self.conv(x) * self.emb(t).permute(0, 3, 1, 2)


class CondModel(nn.Module):
    def __init__(self, body, n_cls=2, K=6, D=6144):
        super().__init__()
        self.body, self.K = body, K                              # shared frozen ResNet-101 body
        self.g_proj = nn.Conv2d(2048, D, 1); self.g_bn = nn.BatchNorm1d(D)
        self.l_proj = nn.Linear(2048, D); self.l_bn = nn.BatchNorm1d(D)
        self.cond_weight = nn.Parameter(torch.randn(1, D, K + 1))
        self.cc1, self.bn1 = CondConv(2 * n_cls, D), nn.BatchNorm2d(D)
        self.cc2, self.bn2 = CondConv(D, D), nn.BatchNorm2d(D)
        self.cc3, self.bn3 = CondConv(D, D), nn.BatchNorm2d(D)
        self.out = nn.Conv2d(D, n_cls, 1)

    def image_prior(self, x, patches):
        B = x.shape[0]
        with torch.no_grad():
            fg = self.body(x)
            pl = patches.reshape(B * self.K, 1, *patches.shape[-2:]).expand(-1, 3, -1, -1)
            fl = self.body(pl).mean((2, 3))
        f_g = self.g_bn(self.g_proj(fg).mean((2, 3)))            # B x D
        f_l = self.l_bn(self.l_proj(fl)).reshape(B, self.K, -1)  # B x K x D
        X = torch.cat([f_g[:, :, None], f_l.permute(0, 2, 1)], 2)   # B x D x (K+1)
        return (torch.softmax(self.cond_weight, -1) * X).sum(-1)    # gated fusion -> B x D

    def denoise(self, y_in, t, Fz):
        h = F.softplus(self.bn1(self.cc1(y_in, t)))
        h = h * Fz[:, :, None, None]
        h = F.softplus(self.bn2(self.cc2(h, t)))
        h = F.softplus(self.bn3(self.cc3(h, t)))
        return self.out(h)


@register('diffmicv2')
class DiffMICv2(Method):
    def build(self):
        self.K, self.C = int(self.opt('K', 6)), 2                # K = number of ROIs (paper: 6)
        self.Np = int(self.opt('Np', 6))                          # Np = noise points per side of the grid (paper: 6)
        self.enc = Encoder(pretrained=not self.a.no_pretrained)
        del self.enc.bb.reduce                                   # only the frozen body is used here
        self.dcg = DCG(self.C, self.K)
        self.cm = CondModel(self.enc.bb.body, self.C, self.K, int(self.opt('D', 6144)))       # H = 6144 (paper)
        self.T = 1000
        betas = torch.linspace(1e-4, 0.02, self.T)
        self.register_buffer('abar', torch.cumprod(1 - betas, 0))
        d = torch.arange(self.Np)
        self.register_buffer('wd', ((d[:, None] - d[None, :]).abs().float() / (self.Np - 1)))   # Eq. 4
        self.prior = self.opts.get('prior', 'prob')
        self.focal = bool(int(self.opt('focal', 0)))              # official-code focal weighting (off: paper Eq. 9)
        self.alpha, self.gamma = self.opt('alpha', 10.0), self.opt('gamma', 1.0)
        self.tf = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(30)])

    def train(self, mode=True):
        super().train(mode)
        self.enc.bb.body.eval(); self.dcg.eval()                 # frozen parts keep eval statistics
        return self

    def labeled_dataset(self):
        return D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], self.tf)

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-3))

    def lr_lambda(self, it):                                     # Sec. IV-B: cosine 1e-3 -> 1e-5 (factor 0.01)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(it, self.a.iters) / self.a.iters))

    def prior_map(self, yg, yl):
        """Eq. 5 on the global/local prior PROBABILITY vectors (Sec. III-C2; the official code uses raw logits;
        --opt prior=logits restores that)."""
        yg, yl = yg.float(), yl.float()
        if self.prior != 'logits':
            yg, yl = yg.softmax(1), yl.softmax(1)
        return self.guided_map(yg, yl)

    def guided_map(self, yg, yl):                                # Eq. 5: B x C -> B x C x Np x Np
        return (1 - self.wd) * yg[:, :, None, None] + self.wd * yl[:, :, None, None]

    def pretrain(self):
        """DCG pre-training on the labeled split (Sec. IV-B): CE on the global AND the local prediction, Adam lr 2e-4,
        100 epochs (batch 16 here, paper 64), then frozen."""
        from torch.utils.data import DataLoader
        S = self.ctx['S']
        bs = min(16, len(S['labeled']))
        dl = DataLoader(self.labeled_dataset(), batch_size=bs, shuffle=True, drop_last=True,
                        num_workers=self.a.workers)
        opt = torch.optim.Adam(self.dcg.parameters(), lr=self.opt('dcg_lr', 2e-4))
        n_it = int(self.opt('dcg_iters', 0)) or int(self.opt('dcg_epochs', 100)) * len(dl)
        self.dcg.train(); it = 0
        while it < n_it:
            for x, y, _ in dl:
                x, y = x.to(self.dev), y.to(self.dev)
                with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
                    _, yg, yl, _ = self.dcg(x)
                loss = F.cross_entropy(yg.float(), y) + F.cross_entropy(yl.float(), y)
                opt.zero_grad(); loss.backward(); opt.step(); it += 1
                if it >= n_it:
                    break
        for p in self.dcg.parameters():
            p.requires_grad_(False)
        self.dcg.eval()
        print(f'DCG pre-trained {n_it} iters, last CE(g)+CE(l) {loss.item():.4f}', flush=True)

    def train_step(self, it, xl, yl, unl):
        """Alg. 1 / Eqs. 7-9: one-hot y0 broadcast to the Np x Np grid, independent t per grid point, eps-MSE."""
        B, N, C = xl.shape[0], self.Np, self.C
        with torch.no_grad():
            yf, yg, yl_p, patches = self.dcg(xl)
        M = self.prior_map(yg, yl_p)
        Fz = self.cm.image_prior(xl, patches)
        y0 = F.one_hot(yl, C).float()[:, None, :].expand(B, N * N, C)
        t = torch.randint(0, self.T, (B, N * N), device=xl.device)
        eps = torch.randn_like(y0)
        ab = self.abar[t][..., None]
        yt = ab.sqrt() * y0 + (1 - ab).sqrt() * eps                  # B x Np^2 x C
        to_grid = lambda v: v.permute(0, 2, 1).reshape(B, C, N, N)
        eps_hat = self.cm.denoise(torch.cat([M, to_grid(yt)], 1), t.reshape(B, N, N), Fz)
        se = (eps_hat.float() - to_grid(eps)) ** 2
        if not self.focal:
            return se.mean(), {}
        p_true = torch.softmax(yf.float(), 1).gather(1, yl[:, None]).squeeze(1)
        w = 1 + self.alpha * (1 - p_true) ** self.gamma
        return (w[:, None, None, None] * se).mean(), {'w': w.mean().item()}

    @torch.no_grad()
    def logits(self, x):
        """Alg. 2: y_T ~ N(0, I) (fixed sampler seed), 10-step DDIM, scores = mean over the Np x Np grid."""
        B, N, C = x.shape[0], self.Np, self.C
        _, yg, yl_p, patches = self.dcg(x)
        M = self.prior_map(yg, yl_p)
        Fz = self.cm.image_prior(x, patches)
        g = torch.Generator(device=x.device).manual_seed(0)
        y = torch.randn(B, C, N, N, device=x.device, generator=g)
        steps = int(self.opt('test_steps', 10)); ratio = self.T // steps
        ts = [i * ratio for i in range(steps)][::-1]               # leading spacing: 900, 800, ..., 0
        for t in ts:
            tt = torch.full((B, N, N), t, device=x.device, dtype=torch.long)
            eps = self.cm.denoise(torch.cat([M, y], 1), tt, Fz).float()
            ab = self.abar[t]; ab_prev = self.abar[t - ratio] if t - ratio >= 0 else torch.tensor(1.0, device=x.device)
            x0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            y = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return y.mean((2, 3))                                      # B x C class scores (softmax[:,1] used for AUC)

    def features(self, x):
        _, _, _, patches = self.dcg(x)
        return self.cm.image_prior(x, patches)
