"""ST-CEM (Li, Li, Jiang, Qian, IEEE TAI 6(6):1529-1539, 2025), re-implemented from the PAPER (Sec. III, IV-B), with
the official code (github.com/SJTUBME-QianLab/GBM-STCEM) used only where the paper is silent. Item-by-item check:
the original paper.

TDAS (Eqs. 1-3, 2-D analogue): each lesion image x and its background b get the SAME sin+tanh warp
  u' = u + A_u sin(pi*(k/2)*(v+1) + phi),  v' = v + A_v tanh(R*u)/tanh(R),  k ~ U(2, 8), R ~ U(1, 3)  (paper ranges)
IICS: b = most similar lesion-free (here: labeled PCOM-) image by cosine (Eq. 4), excluding x's own duplicate cluster.
  L_con = supervised contrastive loss over the lesion features of the batch (Eq. 6, positives = same label, tau 0.5);
  L_sim = mean_i cos(f_l,i, f_u,i) over the MATCHED lesion/background pairs (Eq. 7; delta is a constant).
CEM (Eqs. 8-9): F_force = MLP(f_l - f_u) + MLP(f_l) with a shared linear MLP (as in the code); y = softmax(F_force)
  (no L2-normalisation of the logits; the paper has none).
Loss (Eq. 11): L = CE + 0.8 L_con + 0.6 L_sim.  Adam, lr 0.1 (paper), constant (no schedule in the paper; the code's
  MultiStep milestone at epoch 100 is never reached in the paper's 100 epochs).  Per step 16 lesion + 16 background
  images (paper: batch 40 = 20 + 20).
Shared-protocol deviations (declared): frozen ImageNet ResNet-101 body + trainable 1x1 reduction instead of ResNet-18;
  256 px; 3,000 iterations; labeled split only; validation-based selection; 2-D warp instead of 3-D surface sampling."""
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
from caustd import data as D
from .base import Method, Encoder, register


def pix_vec(img_tensor):                       # (N,3,H,W) normalised -> (N, 64*64) unit vectors from channel 0
    v = F.interpolate(img_tensor[:, :1], size=64, mode='area').flatten(1)
    return F.normalize(v - v.mean(1, keepdim=True), dim=1)


class PairSet(Dataset):
    """Returns stack([x, b(x)]) (2,3,H,W) and the label; balanced classes in expectation (even idx -> class 0),
    as the official sampler draws class-balanced batches."""
    def __init__(self, frame, cache, bg_index, bank_frame, length=100000):
        self.frame, self.cache, self.bg, self.bank, self.n = frame.reset_index(drop=True), cache, bg_index, bank_frame, length
        self.by = {c: np.flatnonzero(self.frame.label.values == c) for c in (0, 1)}

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        c = i % 2 if len(self.by[1]) and len(self.by[0]) else int(self.frame.label.iloc[0])
        j = int(random.choice(self.by[c]))
        img = lambda p: D.to_tensor3(self.cache.get(p).resize((256, 256), Image.BICUBIC))
        x = img(self.frame.path.iloc[j]); b = img(self.bank.path.iloc[self.bg[j]])
        return torch.stack([x, b]), int(self.frame.label.iloc[j]), j


def supcon(z, y, tau=0.5):
    """Eq. 6 (Khosla et al.): anchors i, positives j != i with y_j == y_i, denominator over all k != i;
    averaged over anchors that have at least one positive."""
    z = F.normalize(z, dim=1)
    S = z @ z.t() / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    logp = S - torch.logsumexp(S.masked_fill(eye, float('-inf')), 1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    npos = pos.sum(1)
    keep = npos > 0
    if not keep.any():
        return S.sum() * 0
    return (-(logp * pos).sum(1)[keep] / npos[keep]).mean()


@register('stcem')
class STCEM(Method):
    def build(self):
        self.enc = Encoder(512, pretrained=not self.a.no_pretrained)
        self.head = nn.Linear(512, 2)                                # the "MLP" of Eq. 8, shared (official code)
        self.V = int(self.opt('views', 1))                           # TDAS views per image per step
        self.l1, self.l2, self.tau = self.opt('lambda1', 0.8), self.opt('lambda2', 0.6), self.opt('tau', 0.5)
        S, cache = self.ctx['S'], self.ctx['cache']
        lab = S['labeled'].reset_index(drop=True)
        self.bank_frame = lab[lab.label == 0].reset_index(drop=True)
        img = lambda p: D.to_tensor3(cache.get(p).resize((256, 256), Image.BICUBIC))
        bank_imgs = torch.stack([img(p) for p in self.bank_frame.path])
        self.register_buffer('bank_imgs', bank_imgs, persistent=False)
        self.register_buffer('bank_vec', pix_vec(bank_imgs), persistent=False)
        lab_vec = pix_vec(torch.stack([img(p) for p in lab.path]))
        sim = lab_vec @ self.bank_vec.t()
        same = torch.tensor(lab.global_cluster.values[:, None] == self.bank_frame.global_cluster.values[None, :])
        sim[same] = -2                                               # exclude self + own duplicate cluster
        self.bg_index = sim.argmax(1).numpy()
        self.lab = lab
        self.lr_schedule = 'constant'                                # paper: Adam lr 0.1, no decay

    def labeled_dataset(self):
        return PairSet(self.lab, self.ctx['cache'], self.bg_index, self.bank_frame)

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 0.1))

    def tdas(self, x, b):
        """2-D sin+tanh spatial warp (TDAS analogue of Eqs. 1-3); one random (k, R, phi, A) per image, applied
        identically to the lesion image and its background ("same spatial transformation parameters", Sec. III-B)."""
        B = x.shape[0]; dev = x.device
        k = torch.empty(B, 1, 1, device=dev).uniform_(2, 8)          # periods of sin(theta), theta in [0, k*pi]
        R = torch.empty(B, 1, 1, device=dev).uniform_(1, 3)          # tanh range
        phi = torch.empty(B, 1, 1, device=dev).uniform_(0, 2 * math.pi)
        Au = torch.empty(B, 1, 1, device=dev).uniform_(0.02, 0.06); Av = torch.empty(B, 1, 1, device=dev).uniform_(0.02, 0.06)
        lin = torch.linspace(-1, 1, x.shape[-1], device=dev)
        v, u = torch.meshgrid(lin, lin, indexing='ij')
        u, v = u[None].expand(B, -1, -1), v[None].expand(B, -1, -1)
        u2 = u + Au * torch.sin(math.pi * (k / 2) * (v + 1) + phi)   # (k/2)*(v+1) in [0, k]: sin argument in [0, k*pi]
        v2 = v + Av * torch.tanh(R * u) / torch.tanh(R)
        grid = torch.stack([u2, v2], -1).to(x.dtype).repeat(2, 1, 1, 1)
        out = F.grid_sample(torch.cat([x, b]), grid, mode='bilinear', padding_mode='reflection', align_corners=False)
        return out[:B], out[B:]

    def cem(self, Fx, Fb):
        gx, gb = Fx.mean((2, 3)), Fb.mean((2, 3))
        return self.head(gx - gb) + self.head(gx)                    # Eq. 8; softmax applied by CE / at test (Eq. 9)

    def nearest_bg(self, x):
        idx = (pix_vec(x.float()) @ self.bank_vec.t()).argmax(1)
        return self.bank_imgs[idx].to(x.dtype)

    def logits(self, x):
        Fx, Fb = self.enc.fmap(x), self.enc.fmap(self.nearest_bg(x))
        return self.cem(Fx, Fb)

    def features(self, x):
        return self.enc.fmap(x).mean((2, 3))

    def train_step(self, it, xl, yl, unl):
        x, b = xl[:, 0], xl[:, 1]
        xs, bs = zip(*[self.tdas(x, b) for _ in range(self.V)])
        xv, bv = torch.cat(xs), torch.cat(bs)
        y = yl.repeat(self.V)
        Fx, Fb = self.enc.fmap(xv), self.enc.fmap(bv)
        l_ce = F.cross_entropy(self.cem(Fx, Fb).float(), y)
        fx, fb = Fx.flatten(1).float(), Fb.flatten(1).float()
        l_con = supcon(fx, y, self.tau)
        l_sim = F.cosine_similarity(fx, fb, dim=1).mean()
        loss = l_ce + self.l1 * l_con + self.l2 * l_sim
        return loss, {'ce': l_ce.item(), 'con': l_con.item(), 'sim': l_sim.item()}
