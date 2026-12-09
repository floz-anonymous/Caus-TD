"""BankCausal (Xie, Zhao, Chen, Meng, Zhao, Alam, Li, Zheng, "Beyond Correlation: Causal Intervention for Multi-Label
Medical Image Diagnosis", IEEE TMI 45(8):4315-4326, 2026), re-implemented in plain PyTorch from the official MMPreTrain
code (github.com/davelailai/BankCausal: multi_label_Q2LBankcausal_head.py, swav_loss.py, multi_label_swav_neck.py,
swav_hook.py, configs/ODIR/ODIR_BankCausal.py) following the specification BankCausal.md, and verified against the full
paper on 2026-11-21 (the original paper; where paper and code disagree the paper is followed
unless noted).

Faithful parts: 2-D DETR sine positional encoding (normalised, N_steps=d/2); Query2Label transformer (d=512, 8 heads,
1 post-norm encoder layer, 2 post-norm decoder layers with self-attention, FFN 2048, dropout 0.1, zero tgt + learnable
query embeddings, final decoder LayerNorm; paper p. 4321 "1 and 2 layers"); GroupWiseLinear heads (uniform
+-1/sqrt(d)); confounder bank of prototypes (orthogonal init, L2-normalised, trainable) with an EMA copy (momentum
0.1 -> 0.9 over the warm-up, updated while the prototypes train) and a running prior pi; explicit CausalIntervention
(paper Eq. 12-19; 8 heads x 64; u = Q_F + A*V_S, LayerNorm, dropout 0.1; per-stratum GroupWise logits combined with
pi = backdoor adjustment); y = 0.5*y_co + 0.5*y_ca (Eq. 2); no intervention during the warm-up, then a linear blend;
SwAV on the DETACHED, L2-normalised GAP of the encoder memory (relaxed Sinkhorn Eq. 6-7: eps 0.05, 3 iterations,
alpha 0.1, beta 0.3; swapped prediction with temperature 0.1, normalised as Eq. 9; feature queue used once full);
prior pi <- norm(0.8 pi + 0.2 mean_batch Q_1) every iteration (Eq. 10-11); SwAV weight 1 until the end of the
warm-up, then linear decay to 0, prototypes frozen afterwards; two stochastic views per image with the
classification loss on both (one 2B batch); AsymmetricLoss (sigmoid, gamma- 4, gamma+ 0, clip 0.05), as the paper
uses for all models (p. 4321); SGD lr 5e-3, momentum 0.9, wd 1e-4, linear warm-up (start 0.01) then cosine;
single-view sigmoid inference.

Binary adaptation (from the paper's design rules): the paper treats each disease as one query with its own binary
classifier (Eq. 3-4), so PCOM is L = 1 disease query with one sigmoid logit (returned as [0, z] so that the harness's
softmax equals sigmoid(z)); prototypes K = 2 x L = 2 ("~2x the number of classes for smaller datasets", p. 4320-21,
Table V); queue = one epoch of labeled features (the official ODIR queue of 5,600 equals its training-set size),
rounded down to whole batches. The code's normalisation of the class features along dim=1 (the class axis) is
dropped: Eq. 12 has none, and with one query it would reduce F to sign(F) (opt xnorm=1 restores it).

Declared deviations (shared protocol): shared frozen ImageNet ResNet-101 body + trainable 1x1 reduction (with BN+ReLU,
as in the shared Encoder) instead of a fine-tuned SwAV-ResNet-50 (paper) / ConvNeXt-S (released config); 256-px
grayscale input (8x8 map, PE grid 8); our standard weak augmentation + GaussianBlur(p 0.2, sigma 0.1-1) for the two
views (RandomGrayscale dropped: images are grayscale); labeled batch 16 (x2 views) instead of 32; 20 % labeled split
only; 3,000 iterations with epoch thresholds mapped proportionally (warm-up / no intervention 0-300 it, blend
300-450, SwAV decay 300-900, freeze at 900).

INFERRED: prototypes re-normalised in place before each step (standard SwAV); after the prototype freeze the
Sinkhorn/queue/prior updates keep running under no_grad with zero loss weight; the omitted prototype-diversity term
has no gradient effect in the code (computed under no_grad)."""
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from caustd import data as D
from .base import Method, Encoder, register


def detr_sine_pe(h, w, d, device, temperature=10000.0):
    """DETR PositionEmbeddingSine(num_pos_feats=d/2, normalize=True) -> (h*w) x d (y half first, then x half)."""
    npf = d // 2
    scale = 2 * math.pi
    y = torch.arange(1, h + 1, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(1, w + 1, device=device, dtype=torch.float32)[None, :].expand(h, w)
    y = y / (h + 1e-6) * scale; x = x / (w + 1e-6) * scale
    dim_t = temperature ** (2 * (torch.arange(npf, device=device) // 2) / npf)
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), -1).flatten(2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), -1).flatten(2)
    return torch.cat((py, px), -1).reshape(h * w, d)


class EncLayer(nn.Module):                     # DETR TransformerEncoderLayer, post-norm, pos added to q/k
    def __init__(self, d, nh, ff, p):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=p, batch_first=True)
        self.l1, self.l2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2 = nn.Dropout(p), nn.Dropout(p), nn.Dropout(p)

    def forward(self, src, pos):
        q = src + pos
        src = self.n1(src + self.d1(self.sa(q, q, src, need_weights=False)[0]))
        return self.n2(src + self.d2(self.l2(self.d0(F.relu(self.l1(src))))))


class DecLayer(nn.Module):                     # DETR TransformerDecoderLayer, post-norm (self-attention kept)
    def __init__(self, d, nh, ff, p):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=p, batch_first=True)
        self.ca = nn.MultiheadAttention(d, nh, dropout=p, batch_first=True)
        self.l1, self.l2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2, self.d3 = (nn.Dropout(p) for _ in range(4))

    def forward(self, tgt, mem, pos, qpos):
        q = tgt + qpos
        tgt = self.n1(tgt + self.d1(self.sa(q, q, tgt, need_weights=False)[0]))
        tgt = self.n2(tgt + self.d2(self.ca(tgt + qpos, mem + pos, mem, need_weights=False)[0]))
        return self.n3(tgt + self.d3(self.l2(self.d0(F.relu(self.l1(tgt))))))


class GroupWiseLinear(nn.Module):
    def __init__(self, K, d):
        super().__init__()
        self.W = nn.Parameter(torch.empty(1, K, d)); self.b = nn.Parameter(torch.empty(1, K))
        s = 1.0 / math.sqrt(d)
        nn.init.uniform_(self.W, -s, s); nn.init.uniform_(self.b, -s, s)

    def forward(self, x):                      # x: B x K x d  (or B x K x M x d -> B x M x K)
        if x.dim() == 4:
            return (self.W[:, :, None] * x).sum(-1).transpose(1, 2) + self.b[:, None]
        return (self.W * x).sum(-1) + self.b


class CausalIntervention(nn.Module):
    def __init__(self, d, nh=8, p=0.1, xnorm=False):
        super().__init__()
        self.nh, self.hd, self.xnorm = nh, d // nh, xnorm
        self.Wq, self.Wk, self.Wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(p)

    def forward(self, H, P):                   # H: B x K x d ; P: M x d  -> u: B x K x M x d
        B, K, d = H.shape; M = P.shape[0]
        # Paper Eq. 12: Q_F = F W_Q (no normalisation). The code's confounder_norm normalises along dim=1 (the class
        # axis); with a single disease query that is sign(F), so it is off by default (opt xnorm=1 restores it).
        X = F.normalize(H, dim=1) if self.xnorm else H
        C = F.normalize(P, dim=1).to(H.dtype)
        Q = self.Wq(X).view(B, K, self.nh, self.hd)
        Kc = self.Wk(C).view(M, self.nh, self.hd); V = self.Wv(C).view(M, self.nh, self.hd)
        a = torch.softmax(torch.einsum('bkhe,mhe->bkmh', Q, Kc) / math.sqrt(self.hd), dim=2)   # over strata m
        u = Q[:, :, None] + a[..., None] * V[None, None]                                        # B K M h e
        return self.drop(self.norm(u.reshape(B, K, M, d)))


class TwoViewSet(Dataset):
    """Two stochastic views (weak aug + GaussianBlur p 0.2) per labeled image -> (2,3,H,W), label, idx."""
    def __init__(self, frame, cache, weak, out=256):
        self.p, self.y = frame.path.tolist(), frame.label.astype(int).tolist()
        self.cache, self.weak, self.out = cache, weak, out
        self.blur = T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 1.0))], p=0.2)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC)
        v = [D.to_tensor3(self.blur(self.weak(img)), self.out) for _ in range(2)]
        return torch.stack(v), self.y[i], i


def asymmetric_loss(z, y, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
    """MMPreTrain AsymmetricLoss (use_sigmoid=True, defaults gamma+ 0, gamma- 4, clip 0.05), reduced as the multi-label
    head does (sum over labels, mean over samples). z: B x L logits, y: B x L {0,1}."""
    p = torch.sigmoid(z.float()); y = y.float()
    pt = (1 - p + clip).clamp(max=1) * (1 - y) + p * y if clip > 0 else (1 - p) * (1 - y) + p * y
    w = (1 - pt).pow(gamma_pos * y + gamma_neg * (1 - y))
    return (-torch.log(pt.clamp(min=eps)) * w).sum() / z.shape[0]


@torch.no_grad()
def relaxed_sinkhorn(s, eps=0.05, iters=3, alpha=0.1, beta=0.3):
    """s: N x M scores -> N x M codes (official relaxed Sinkhorn)."""
    s = s.float()
    Q = torch.exp((s - s.max()) / eps).t()     # M x N (max shift cancels in the normalisation)
    Q /= Q.sum()
    M, N = Q.shape
    for _ in range(iters):
        u = Q.sum(1, keepdim=True)
        Q = Q / u.pow(1 - alpha) / (M ** alpha)
        v = Q.sum(0, keepdim=True)
        Q = Q / v.pow(1 - beta) / (N ** beta)
        Q = Q / Q.sum() * N
    return Q.t()


@register('bankcausal')
class BankCausal(Method):
    def build(self):
        d = self.d = 512
        self.K = 1                                                # one query per disease (paper Eq. 3-4): PCOM
        self.M = int(self.opt('M', 2 * self.K))                   # paper p. 4320-21: K ~ 2x #classes for small sets
        # queue = one epoch of labeled features (official ODIR queue 5,600 = its training-set size), whole batches
        bs = min(self.a.bs_lab, len(self.ctx['S']['labeled']))
        self.qlen = int(self.opt('queue', max(bs, len(self.ctx['S']['labeled']) // bs * bs)))
        self.asl = dict(gamma_pos=self.opt('gamma_pos', 0.0), gamma_neg=self.opt('gamma_neg', 4.0),
                        clip=self.opt('clip', 0.05))
        n = self.a.iters
        self.t_warm = int(self.opt('warm_frac', 0.1) * n)         # 10/100 epochs -> 300 it
        self.t_blend = int(self.opt('blend_frac', 0.15) * n)      # 15/100 -> 450 it
        self.t_freeze = int(self.opt('freeze_frac', 0.3) * n)     # 30/100 -> 900 it
        self.enc = Encoder(d, pretrained=not self.a.no_pretrained)
        self.encoder = nn.ModuleList([EncLayer(d, 8, 2048, 0.1)])
        self.decoder = nn.ModuleList([DecLayer(d, 8, 2048, 0.1) for _ in range(2)])
        self.dec_norm = nn.LayerNorm(d)
        self.query = nn.Embedding(self.K, d)
        self.fc = GroupWiseLinear(self.K, d)       # global branch
        self.out = GroupWiseLinear(self.K, d)      # per-stratum classifier
        self.ci = CausalIntervention(d, xnorm=bool(int(self.opt('xnorm', 0))))
        P = torch.linalg.qr(torch.randn(d, self.M))[0].t()        # M x d orthonormal rows
        self.prototypes = nn.Parameter(F.normalize(P, dim=1))
        self.register_buffer('P_ema', self.prototypes.detach().clone())
        self.register_buffer('prior', torch.full((self.M,), 1.0 / self.M))
        self.register_buffer('queue', torch.zeros(2, self.qlen, d))
        self.register_buffer('q_filled', torch.zeros((), dtype=torch.long))
        self.register_buffer('cur_it', torch.zeros((), dtype=torch.long))
        warm = max(1, self.t_warm)
        self.lr_lambda = lambda it: (0.01 + 0.99 * it / warm) if it < warm else \
            0.5 * (1 + math.cos(math.pi * min(it - warm, n - warm) / max(1, n - warm)))

    def labeled_dataset(self):
        return TwoViewSet(self.ctx['S']['labeled'], self.ctx['cache'], self.ctx['weak'])

    def make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.opt('lr', 5e-3), momentum=0.9, weight_decay=self.opt('wd', 1e-4))

    def q2l(self, x):
        S = self.enc.fmap(x)                                    # B x d x h x w
        B, d, h, w = S.shape
        pos = detr_sine_pe(h, w, d, x.device).to(S.dtype)[None]
        src = S.flatten(2).transpose(1, 2)
        for l in self.encoder:
            src = l(src, pos)
        qpos = self.query.weight[None].expand(B, -1, -1).to(src.dtype)
        tgt = torch.zeros_like(qpos)
        for l in self.decoder:
            tgt = l(tgt, src, pos, qpos)
        return self.dec_norm(tgt), src                          # H: B x K x d ; memory: B x hw x d

    def head(self, H):
        it = int(self.cur_it)
        z_glob = self.fc(H)
        z_plain = self.out(H)
        if it < self.t_warm:
            z_c = z_plain
        else:
            u = self.ci(H, self.P_ema)
            pr = (self.prior + 1e-8) / (self.prior + 1e-8).sum()
            z_c = (pr.to(u.dtype)[None, :, None] * self.out(u)).sum(1)      # backdoor adjustment over strata
            if it < self.t_blend:
                al = (it - self.t_warm) / max(1, self.t_blend - self.t_warm)
                z_c = al * z_c + (1 - al) * z_plain
        return 0.5 * z_glob + 0.5 * z_c

    @staticmethod
    def two_class(z):                                           # B x 1 PCOM logit -> [0, z]: softmax[:,1] = sigmoid(z)
        return torch.cat([torch.zeros_like(z), z], 1)

    def logits(self, x):
        return self.two_class(self.head(self.q2l(x)[0]))

    def features(self, x):
        return self.q2l(x)[0].mean(1)

    def swav(self, f, train_protos):
        """f: 2 x B x d normalised (detached) features. Returns loss (graph through prototypes only if train_protos)."""
        with torch.no_grad():
            self.prototypes.data.copy_(F.normalize(self.prototypes.data, dim=1))
        P = self.prototypes if train_protos else self.prototypes.detach()
        V, B = f.shape[:2]
        s = [f[v] @ P.float().t() for v in range(V)]
        full = int(self.q_filled) >= self.qlen
        loss, qb_all, qq_all = 0.0, [], []
        for v in range(V):
            with torch.no_grad():
                if full:
                    sq = self.queue[v] @ P.detach().float().t()
                    q = relaxed_sinkhorn(torch.cat([sq, s[v].detach()]))
                    qq_all.append(q[:-B]); q = q[-B:]
                else:
                    q = relaxed_sinkhorn(s[v].detach())
                qb_all.append(q)
            for v2 in range(V):
                if v2 != v:
                    loss = loss - (q * F.log_softmax(s[v2] / 0.1, dim=1)).sum(1).mean() / (V - 1)
        # Paper Eq. 9: 1/(B(V-1)) summed over all ordered view pairs (the code additionally divides by V; not done).
        with torch.no_grad():
            # Paper Eq. 10-11 (p. 4319): pi* = batch mean of the view-1 codes Q_1, pi <- 0.8 pi + 0.2 pi*, every
            # iteration. (Code: last view, 0.6 batch + 0.4 queue mix, only once the queue is full; not followed.)
            a_star = qb_all[0].mean(0)
            pr = 0.8 * self.prior + 0.2 * a_star / a_star.sum()
            self.prior.copy_(pr / pr.sum())
            for v in range(V):                                  # FIFO queue
                self.queue[v, B:] = self.queue[v, :-B].clone()
                self.queue[v, :B] = f[v]
            self.q_filled.add_(B)
        return loss

    def train_step(self, it, xl, yl, unl):
        self.cur_it.fill_(it)
        B = xl.shape[0]
        x = torch.cat([xl[:, 0], xl[:, 1]])                     # view-major 2B batch
        H, mem = self.q2l(x)
        z = self.head(H)                                        # 2B x 1 PCOM logit
        l_cls = asymmetric_loss(z, yl.repeat(2)[:, None], **self.asl)   # paper p. 4321: ASL for all models
        f = F.normalize(mem.detach().float().mean(1), dim=1).view(2, B, -1)
        train_protos = it < self.t_freeze
        l_swav = self.swav(f, train_protos)
        if it < self.t_warm:
            w = 1.0
        elif it < self.t_freeze:
            w = 1.0 - (it - self.t_warm) / max(1, self.t_freeze - self.t_warm)
        else:
            w = 0.0
        loss = l_cls + (w * l_swav if train_protos else 0.0 * l_swav)
        return loss, {'cls': l_cls.item(), 'swav': float(l_swav.detach()), 'w_swav': w}

    def after_step(self, it):
        if it >= self.t_freeze:                                 # code: EMA updated only while prototypes train
            return
        mu = 0.1 + 0.8 * min(1.0, it / max(1, self.t_warm))       # EMA momentum 0.1 -> 0.9 over the warm-up
        with torch.no_grad():
            self.P_ema.copy_(F.normalize(mu * self.P_ema + (1 - mu) * F.normalize(self.prototypes.detach(), dim=1), dim=1))
