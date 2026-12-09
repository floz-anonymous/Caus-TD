"""CaMIL (Chen, Sun, Zhao, AAAI 2024), re-implemented from the paper (no official code) following the specification CaMIL.md.
Bag = one image; instances = the 64 cells of the frozen ResNet-101 8x8 feature map projected by the trainable 1x1
reduction (= CaMIL's per-instance FC). ABMIL aggregator -> z. Front-door adjustment via NWGM (Eq. 7-8):
phi = (1/K) softmax((Wq z)(Wk x')^T / sqrt(d)) Wv x' over K=8 k-means centres x' of a buffer of projected training
instances, re-clustered every epoch (labeled training images only; never val/test). logits = MLP([z, phi]); CE only.
Adam lr 2e-4, wd 5e-4, constant lr (paper); trained on the labeled split (fully supervised)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from caustd import data as D
from .base import Method, Encoder, register


def kmeans(x, k, iters=100, n_init=3, seed=0):
    """k-means++ init, Euclidean, best of n_init by inertia; empty clusters re-seeded from the farthest point."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    best, best_in = None, float('inf')
    for r in range(n_init):
        c = x[torch.randint(len(x), (1,), generator=g, device=x.device)]
        for _ in range(1, k):
            d = torch.cdist(x, c).min(1)[0] ** 2
            c = torch.cat([c, x[torch.multinomial(d / d.sum(), 1, generator=g)]])
        for _ in range(iters):
            a = torch.cdist(x, c).argmin(1)
            newc = torch.stack([x[a == j].mean(0) if (a == j).any() else x[torch.cdist(x, c).min(1)[0].argmax()]
                                for j in range(k)])
            if torch.allclose(newc, c, atol=1e-5):
                break
            c = newc
        inertia = (torch.cdist(x, c).min(1)[0] ** 2).sum().item()
        if inertia < best_in:
            best, best_in = c, inertia
    return best


@register('camil')
class CaMIL(Method):
    lr_schedule = 'constant'

    def build(self):
        self.d, self.K = 512, int(self.opt('K', 8))
        self.enc = Encoder(self.d, pretrained=not self.a.no_pretrained)
        self.V = nn.Linear(self.d, 128); self.w = nn.Linear(128, 1)            # ABMIL (non-gated)
        self.Wq, self.Wk, self.Wv = (nn.Linear(self.d, self.d) for _ in range(3))
        self.head = nn.Sequential(nn.Linear(2 * self.d, self.d), nn.ReLU(True), nn.Dropout(0.25), nn.Linear(self.d, 2))
        self.register_buffer('centres', torch.zeros(self.K, self.d))
        S = self.ctx['S']
        self.refresh_every = max(1, len(S['labeled']) // min(self.a.bs_lab, len(S['labeled'])))

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 2e-4), weight_decay=self.opt('wd', 5e-4))

    def instances(self, x):
        return self.enc.fmap(x).flatten(2).transpose(1, 2)                    # B x 64 x d

    @torch.no_grad()
    def refresh(self):
        was = self.training; self.eval()
        dl = DataLoader(D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], None), batch_size=64,
                        shuffle=False, num_workers=self.a.workers)
        buf = []
        for x, _, _ in dl:
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
                buf.append(self.instances(x.to(self.dev)).float().reshape(-1, self.d))
        buf = torch.cat(buf)
        if len(buf) > 4000 * len(self.ctx['S']['labeled']):
            buf = buf[torch.randperm(len(buf), device=buf.device)[:4000 * len(self.ctx['S']['labeled'])]]
        self.centres.copy_(kmeans(buf, self.K))
        self.train(was)

    def pretrain(self):
        self.refresh()                                                          # centres from the untrained FC

    def after_step(self, it):
        if (it + 1) % self.refresh_every == 0:                                  # once per pass over the labeled set
            self.refresh()

    def bag(self, x):
        h = self.instances(x)
        a = torch.softmax(self.w(torch.tanh(self.V(h))), dim=1)
        z = (a * h).sum(1)
        c = self.centres.to(z.dtype)
        att = torch.softmax(self.Wq(z) @ self.Wk(c).t() / math.sqrt(self.d), dim=-1)
        phi = (1.0 / self.K) * att @ self.Wv(c)
        return z, phi

    def logits(self, x):
        z, phi = self.bag(x)
        return self.head(torch.cat([z, phi], 1))

    def features(self, x):
        return self.bag(x)[0]

    def train_step(self, it, xl, yl, unl):
        return F.cross_entropy(self.logits(xl).float(), yl), {}
