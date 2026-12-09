"""CaPC (Qu, Xiao, Wei, Qian, MedIA 94:103154, 2024, "A causality-inspired generalized model for automated pancreatic
cancer diagnosis"), re-implemented from the full text (Sec. 3, Eqs. 1-14, Figs. 3-4, Sec. 4.2). Item-by-item check:
the original paper. No public code. Fully supervised: trained on the labeled split only.

What the paper specifies and this module implements (page numbers of the MedIA PDF):
  * gtheta(x) = shared feature extractor -> z; three branch extractors f_I, f_C, f_T on z (Sec. 3.1.3, Fig. 3, p.5).
  * Continuous imaging branch (Sec. 3.2, p.5-6): a generator produces each training image at modality correlation
    coefficients on the arterial -> venous -> delayed axis, m in {0.8, 0.9, 1} from each side (5 levels, Fig. 4);
    a regression head R_I(z^I) is trained with MSE on the level (Eq. 5); a prototype P[m_j] per level = EMA of the
    embeddings of that level; continuous Monte-Carlo sampling m' ~ N(0, 0.01) on the (signed) axis and
    z~I = alpha P[m_j] + (1 - alpha) P[m_k] from the two nearest levels (Eq. 6).
  * Pancreatic feature diversification branch (Sec. 3.3, p.6): texture-based automated grouping (threshold k1 ->
    binary map -> number of contours -> g groups), classifier h_T on z^T with CE (Eq. 7), feature-level gradient
    augmentation z~T = z^T + eta * eps * cos(beta) * G/||G||, G = grad_{z^T} l(h_T(z^T), T), eta ~ U[0,1] (Eq. 8).
  * Classification branch: L_C = CE(h_C(z^C), y) (Eq. 9); orthogonality L_orth = mean_i <H^I/|H^I|, H^C/|H^C|>
    with H = GAP(z) (Eq. 10), same for T vs C.
  * Causal intervention block (Sec. 3.4, p.7): randomly selected non-causal features concatenated with the causal
    feature, L_IC = CE(h([z~I, z^C]), y) (Eq. 11), L_TC = CE(h([z~T, z^C]), y) (Eq. 12).
  * L = L_C + lambda1 (L_I + L_T + L_IC + L_TC) + lambda2 (L_orth_I2C + L_orth_T2C), lambda1 = 1, lambda2 = 0.01
    (Eq. 13, Sec. 4.2); intervention terms switched on "after several epochs" (Sec. 3.5).
  * Adam, lr 1e-3, lr x 0.9 every 50 epochs (Sec. 4.2). Inference: argmax h_C(f_C(g(x))) only (Eq. 14).

Remaining deviations (reasons in the verification file):
  1. Shared protocol: frozen ImageNet ResNet-101 body + trainable 1x1 reduction as g (paper: simplified 3D-ResNet
     trained end-to-end), 2-D 256x256 input, labeled batch 16 (paper 32), 3,000 iterations, harness grad-clip 5,
     harness weak flip/crop (the paper names no other augmentation), validation-based selection.
  2. Generator: the paper's CycleGAN/DLOW multiphase-CT generator needs arterial/venous/delayed CT pairs, which do
     not exist for ultrasound. Replaced by a deterministic parametric acquisition model on the same 5-level axis:
     m = 1 is the original image; the 'arterial-side' anchor is brighter (gamma .6, gain 1.25, offset +.1, depth
     ramp +.3) and the 'delayed-side' anchor darker (gamma 1.6, gain .75, offset -.1, ramp -.3); level m on a side
     uses strength s = (1 - m)/0.2 interpolated in parameter space (log-gamma). Each labeled image gets one level
     drawn uniformly per step.
  3. Grouping: no ovary segmentation is available, so the whole 64x64-downsampled image is binarised at k1 = Otsu
     threshold of the labeled training images and the connected components (area >= 4 px) are counted; G = 3
     groups at the count tertiles of the labeled split (k1 and g are not given in the paper).
  4. Unspecified values chosen here: branch extractors = Conv3x3(512->256)+BN+ReLU (ReLU makes Eq. 10's plain
     inner product >= 0, so minimising it means orthogonality); regression target = signed level u in
     {-1,-.5,0,.5,1} (= (m - 1)/0.2 with the side sign; a plain m would give the two 0.9 levels the same target);
     prototype EMA momentum 0.9; eps = 0.5 x mean ||z^T|| of the batch; beta ~ U(-pi/2, pi/2); intervention
     starts after 5 epochs of the labeled set; 'every 50 epochs' uses epochs of our labeled set.
  5. Eqs. 11-12 write the main classifier h_C on the concatenation [z_nc, z^C] (2n inputs) while Eq. 14 uses h_C
     on z^C alone (n inputs); a separate linear intervention head on the 2n-dim concatenation, shared by Eqs. 11
     and 12, is used. Random selection = a random batch permutation of the augmented non-causal features.
The texture group label travels with the class label (y_enc = y + 2 g) through the harness's labeled loader;
train_step decodes it. The harness never sees y_enc outside train_step."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from caustd import data as D
from caustd.data import IMNET_MEAN, IMNET_STD
from .base import Method, Encoder, register

LEVELS = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])        # signed (1 - m)/0.2: AP 0.8, AP 0.9, VP 1, DP 0.9, DP 0.8
ANCHOR = {+1: dict(gam=1.6, a=0.75, b=-0.10, t=-0.3),     # delayed-side anchor (darker), reached at m = 0.8
          -1: dict(gam=0.6, a=1.25, b=+0.10, t=+0.3)}     # arterial-side anchor (brighter)


def branch(d_in, d_out):
    return nn.Sequential(nn.Conv2d(d_in, d_out, 3, padding=1, bias=False), nn.BatchNorm2d(d_out), nn.ReLU(True))


def otsu(hist):
    p = hist / hist.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(len(p))); mt = mu[-1]
    sb = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return int(np.argmax(sb))


@register('capc')
class CaPC(Method):
    def build(self):
        self.d, self.n = 512, int(self.opt('n', 256))
        self.G = int(self.opt('groups', 3))
        self.enc = Encoder(self.d, pretrained=not self.a.no_pretrained)
        self.f_I, self.f_C, self.f_T = branch(self.d, self.n), branch(self.d, self.n), branch(self.d, self.n)
        self.R_I = nn.Linear(self.n, 1)                       # continuous image regression predictor (Eq. 5)
        self.h_C = nn.Linear(self.n, 2)                       # tumour-discriminative classifier (Eqs. 9, 14)
        self.h_T = nn.Linear(self.n, self.G)                  # texture-group classifier (Eq. 7)
        self.h_int = nn.Linear(2 * self.n, 2)                 # classifier on [z_nc, z_C] (Eqs. 11-12)
        self.lam1, self.lam2 = self.opt('lam1', 1.0), self.opt('lam2', 0.01)
        self.eps_rel, self.proto_m = self.opt('eps_rel', 0.5), self.opt('proto_m', 0.9)
        self.mc_var = self.opt('mc_var', 0.01)                # N(0, 0.01) on the m axis (Sec. 3.2.2)
        self.register_buffer('levels', LEVELS.clone())
        self.register_buffer('proto', torch.zeros(len(LEVELS), self.n))
        self.register_buffer('proto_init', torch.zeros(len(LEVELS), dtype=torch.bool))
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1))
        n_lab = len(self.ctx['S']['labeled'])
        ipe = max(1, math.ceil(n_lab / min(self.a.bs_lab, n_lab)))           # iterations per epoch of our split
        self.ipe = ipe
        self.ci_start = int(self.opt('ci_epochs', 5)) * ipe                    # "after several epochs" (Sec. 3.5)
        self.lr_lambda = lambda it: 0.9 ** (it // (50 * ipe))                   # x0.9 every 50 epochs (Sec. 4.2)

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-3))              # Adam, lr 1e-3 (Sec. 4.2)

    # ------------------------------------------------------------ texture-based automated grouping (Sec. 3.3)
    def _small(self, p):
        return np.asarray(self.ctx['cache'].get(p).resize((64, 64), Image.BOX), dtype=np.uint8)

    def pretrain(self):
        from scipy import ndimage
        lab = self.ctx['S']['labeled']
        ims = [self._small(p) for p in lab.path]
        k1 = otsu(np.bincount(np.concatenate([i.ravel() for i in ims]), minlength=256).astype(float))
        counts = []
        for im in ims:
            lbl, n = ndimage.label(im > k1)
            sizes = np.bincount(lbl.ravel())[1:] if n else np.zeros(0)
            counts.append(int((sizes >= 4).sum()))
        counts = np.array(counts)
        edges = np.unique(np.quantile(counts, np.linspace(0, 1, self.G + 1)[1:-1]))
        self.group = np.searchsorted(edges, counts, side='right').astype(int)   # 0..G-1
        self.texture_info = dict(k1=k1, edges=edges.tolist(), count_mean=float(counts.mean()),
                                 group_sizes=np.bincount(self.group, minlength=self.G).tolist())
        print(f'[capc] texture grouping: {self.texture_info}', flush=True)

    def labeled_dataset(self):
        ds = D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], self.ctx['weak'])
        ds.y = [int(y) + 2 * int(g) for y, g in zip(ds.y, self.group)]            # y_enc = y + 2 g
        return ds

    # ------------------------------------------------------------ imaging heterogeneity simulation (Sec. 3.2.1)
    def generate(self, x, u):
        """x: normalised 3-ch batch; u: signed level per sample in [-1, 1] (0 = original image)."""
        g = (x[:, :1] * self.std[:, :1] + self.mean[:, :1]).clamp(0, 1)
        B, _, H, _ = g.shape
        s = u.abs().view(B, 1, 1, 1)
        side = torch.where(u >= 0, 1, -1).view(B, 1, 1, 1)
        par = {k: torch.where(side > 0, ANCHOR[+1][k], ANCHOR[-1][k]).float() for k in ('gam', 'a', 'b', 't')}
        gam = torch.exp(s * torch.log(par['gam']))
        a, b, t = 1 + s * (par['a'] - 1), s * par['b'], s * par['t']
        ramp = 1 + t * (torch.arange(H, device=g.device).float().view(1, 1, H, 1) / H - 0.5)
        out = (a * g.clamp_min(1e-6) ** gam * ramp + b).clamp(0, 1)
        return (out.expand(-1, 3, -1, -1) - self.mean) / self.std

    # ------------------------------------------------------------ representation
    def branches(self, x):
        z = self.enc.fmap(x)
        return [f(z).mean((2, 3)) for f in (self.f_I, self.f_C, self.f_T)]        # H = GAP(z^.)

    def logits(self, x):
        return self.h_C(self.f_C(self.enc.fmap(x)).mean((2, 3)))                 # Eq. 14

    def features(self, x):
        return self.f_C(self.enc.fmap(x)).mean((2, 3))

    # ------------------------------------------------------------ continuous Monte-Carlo sampling (Eq. 6)
    @torch.no_grad()
    def update_proto(self, hI, k):
        for j in range(len(self.levels)):
            sel = k == j
            if sel.any():
                mu = hI[sel].float().mean(0)
                if self.proto_init[j]:
                    self.proto[j].mul_(self.proto_m).add_(mu, alpha=1 - self.proto_m)
                else:
                    self.proto[j].copy_(mu); self.proto_init[j] = True

    @torch.no_grad()
    def mc_sample(self, B):
        if not bool(self.proto_init.all()):
            return None
        m = torch.randn(B, device=self.proto.device) * math.sqrt(self.mc_var)     # signed offset from VP (m units)
        u = (m / 0.2).clamp(-1, 1)                                                # in level units
        L = self.levels
        k = torch.searchsorted(L, u.contiguous(), right=False).clamp(1, len(L) - 1)
        j = k - 1
        alpha = ((L[k] - u) / (L[k] - L[j])).unsqueeze(1)
        return alpha * self.proto[j] + (1 - alpha) * self.proto[k]

    # ------------------------------------------------------------ training
    def train_step(self, it, xl, yl, unl):
        y, g = yl % 2, yl // 2
        B = xl.shape[0]
        k = torch.randint(0, len(self.levels), (B,), device=xl.device)
        x = self.generate(xl.float(), self.levels[k])
        hI, hC, hT = self.branches(x)
        hI, hC, hT = hI.float(), hC.float(), hT.float()
        L_C = F.cross_entropy(self.h_C(hC), y)                                    # Eq. 9
        L_I = F.mse_loss(self.R_I(hI).squeeze(1), self.levels[k])                 # Eq. 5
        L_T = F.cross_entropy(self.h_T(hT), g)                                    # Eq. 7
        cos = lambda p, q: (F.normalize(p, dim=1) * F.normalize(q, dim=1)).sum(1).mean()
        L_oI, L_oT = cos(hI, hC), cos(hT, hC)                                     # Eq. 10
        self.update_proto(hI.detach(), k)
        logs = {'LC': L_C.item(), 'LI': L_I.item(), 'LT': L_T.item(), 'oI': L_oI.item(), 'oT': L_oT.item()}
        L_IC = L_TC = torch.zeros((), device=xl.device)
        zI = self.mc_sample(B) if it >= self.ci_start else None
        if zI is not None:
            # feature-level gradient-based augmentation of z^T (Eq. 8)
            hT_d = hT.detach().requires_grad_(True)
            with torch.enable_grad():
                Gaug, = torch.autograd.grad(F.cross_entropy(self.h_T(hT_d), g, reduction='sum'), hT_d)
            eps = self.eps_rel * hT.detach().norm(dim=1).mean()
            eta = torch.rand(B, 1, device=xl.device)
            cb = torch.cos(torch.empty(B, 1, device=xl.device).uniform_(-math.pi / 2, math.pi / 2))
            zT = hT + eta * eps * cb * Gaug / (Gaug.norm(dim=1, keepdim=True) + 1e-12)
            pI, pT = torch.randperm(B, device=xl.device), torch.randperm(B, device=xl.device)
            L_IC = F.cross_entropy(self.h_int(torch.cat([zI[pI], hC], 1)), y)     # Eq. 11
            L_TC = F.cross_entropy(self.h_int(torch.cat([zT[pT], hC], 1)), y)     # Eq. 12
        logs.update(LIC=L_IC.item(), LTC=L_TC.item())
        loss = L_C + self.lam1 * (L_I + L_T + L_IC + L_TC) + self.lam2 * (L_oI + L_oT)   # Eq. 13
        return loss, logs
