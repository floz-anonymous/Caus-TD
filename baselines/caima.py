"""CaIMA (Huang, Wang, Liao, Liu, "Multi-attentional causal intervention networks for medical image diagnosis",
Knowledge-Based Systems 299:111993, 2024), re-implemented from the full text (Sec. 3, Eqs. 1-10, Sec. 4.1.3, 4.4.2).
Item-by-item check: the original paper. No public code. Fully supervised (labeled split only).

What the paper specifies and this module implements (page numbers of the KBS PDF):
  * Multi-region attention: A = ReLU(BN(Conv1x1(F))), M maps; BAP S_m = (1/HW) sum F * A_m (Sec. 3.2, Eq. 1, p.4).
    M = 4, the paper's value for its binary COVID-19 CT dataset (Sec. 4.1.3, p.7; Kvasir 5, ISIC 4).
  * Attention-driven data augmentation (ADDA, training; Eq. 2, p.4): one attention map A_k chosen at random,
    normalised, drop mask D_k = 0 where A#_k > sigma = 0.5, X_a = X * D_k. ADDA is used INSTEAD of random
    rotation / crop / flip (Sec. 3.3), so the labeled loader applies no random augmentation.
  * Causal intervention (Sec. 3.4, Eqs. 6-8, p.5-6): A* ~ U(0, 2) at every position (best mode, Table 5),
    Y_effect = Y(A) - Y(A*), L_C = CE(Y, Y_effect); the augmented image does not go through the intervention
    module (Fig. 2 caption).
  * Non-overlapping multiple attentional guidance loss (Eq. 4, p.5): per-attention feature centres c_m,
    L_N = sum_b sum_m max(||S_m - c_m||_2 - m_intra, 0) + sum_{i != j} max(m_inter - ||c_i - c_j||_2, 0),
    m_intra = 0.05, m_inter = 0.2; centre update c <- c - kappa (c - mean_b S), kappa = 0.05 (Eq. 5, Sec. 4.1.3).
  * L = w1 L_S + w2 L_C + w3 L_N with L_S = CE(Y, Y') + CE(Y, Y'_a) (Eqs. 9-10); w1 = w3 = 1, w2 = 0.5 (the paper
    prints "w1 = w3 = 1 and w1 = 0.5"; the second w1 can only be w2).
  * Inference with the category refinement module (CRM, Sec. 3.3, Eq. 3, Fig. 3): prediction = average of the
    predictions for the original image, the attention-cropped image (X * C_k cropped to the mask's box and
    upsampled, C_k = A#_k > theta) and the attention-dropped image (Eq. 2).
  * ResNet-101 backbone (Sec. 4.1.3), lr 1e-3.

Remaining deviations (reasons in the verification file):
  1. Shared protocol: frozen ImageNet ResNet-101 body + trainable 1x1 reduction (paper fine-tunes ResNet-101),
     256x256 input (paper 224), labeled batch 16 (paper 32), 3,000 iterations, harness grad-clip 5,
     validation-based selection.
  2. Not given in the paper, taken from CAL (Rao et al. ICCV 2021, the paper's ref. [19], the WS-DAN/CAL code base
     this design follows): signed-sqrt + L2 normalisation of the BAP feature and a x100 scale before the bias-free
     linear classifier (without it the margins 0.05 / 0.2 of Eq. 4 have no fixed scale); SGD momentum 0.9,
     weight decay 1e-5 (the paper gives only lr 1e-3); CAL's per-epoch decay 0.9^(epoch/2) mapped onto the paper's
     40-epoch COVID-19 budget, i.e. lr(it) = 1e-3 * 0.9^(20 it / iters); A_k at test = mean of the M maps;
     crop threshold theta = 0.1 (CAL); equal CRM weights (the paper says only "weighted average").
  3. Eq. 4 centres follow Eq. 5 (EMA, no gradient of their own); the batch-updated centre is kept differentiable
     w.r.t. the current batch features within the step, so the inter-centre margin term acts on the attention
     features (otherwise it would carry no gradient)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from caustd import data as D
from .base import Method, Encoder, register


@register('caima')
class CaIMA(Method):
    def build(self):
        self.M = int(self.opt('heads', 4)); self.C = 512
        self.enc = Encoder(self.C, pretrained=not self.a.no_pretrained)
        self.att = nn.Sequential(nn.Conv2d(self.C, self.M, 1, bias=False), nn.BatchNorm2d(self.M, eps=1e-3), nn.ReLU(True))
        self.fc = nn.Linear(self.M * self.C, 2, bias=False)
        self.register_buffer('center', torch.zeros(self.M, self.C))        # one centre per attention map (Eq. 4)
        self.register_buffer('center_init', torch.zeros((), dtype=torch.bool))
        self.w1, self.w2, self.w3 = self.opt('w1', 1.0), self.opt('w2', 0.5), self.opt('w3', 1.0)
        self.m_intra, self.m_inter, self.kappa = self.opt('m_intra', 0.05), self.opt('m_inter', 0.2), self.opt('kappa', 0.05)
        self.sigma, self.theta = self.opt('sigma', 0.5), self.opt('theta', 0.1)
        n = self.a.iters
        self.lr_lambda = lambda it: 0.9 ** (20 * it / n)          # CAL decay over the paper's 40 epochs (COVID-19)

    def make_optimizer(self, params):
        return torch.optim.SGD(params, lr=self.opt('lr', 1e-3), momentum=0.9, weight_decay=1e-5)

    def labeled_dataset(self):
        return D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], None)   # ADDA replaces random aug (Sec. 3.3)

    @staticmethod
    def bap(X, A):
        f = torch.einsum('bchw,bmhw->bmc', X, A) / (X.shape[2] * X.shape[3])     # Eq. 1
        B, M, C = f.shape
        f = f.flatten(1)
        f = torch.sign(f) * torch.sqrt(f.abs() + 1e-6)
        return F.normalize(f, dim=1).view(B, M, C)

    def forward_all(self, x, counterfactual=True):
        X = self.enc.fmap(x).float()
        A = self.att(X)
        S = self.bap(X, A)
        logits = self.fc(100 * S.flatten(1))
        y_eff = None
        if counterfactual:
            A_star = torch.empty_like(A).uniform_(0, 2)                           # random intervention U(0, 2)
            y_eff = logits - self.fc(100 * self.bap(X, A_star).flatten(1))       # Eq. 7
        return logits, y_eff, S, A

    def _norm_up(self, a, H):
        a = F.interpolate(a.float(), size=(H, H), mode='bilinear', align_corners=False)[:, 0]
        return a / (a.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-12)                # A#_k in [0, 1]

    def drop(self, x, a):
        return x * (self._norm_up(a, x.shape[-1]) <= self.sigma).unsqueeze(1).to(x.dtype)   # Eq. 2

    def crop(self, x, a):
        H = x.shape[-1]
        an = self._norm_up(a, H)
        out = []
        for b in range(x.shape[0]):
            m = an[b] > self.theta                                               # Eq. 3
            ys, xs = torch.nonzero(m, as_tuple=True)
            if len(ys) == 0:
                out.append(x[b]); continue
            xc = x[b] * m.to(x.dtype)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            out.append(F.interpolate(xc[None, :, y0:y1, x0:x1], size=(H, H), mode='bilinear', align_corners=False)[0])
        return torch.stack(out)

    def non_overlap(self, S):
        """Eq. 4 with the Eq. 5 centre update. S: B x M x C (features of the original images)."""
        if not bool(self.center_init):
            self.center.copy_(S.detach().mean(0)); self.center_init.fill_(True)
        c = self.center - self.kappa * (self.center - S.mean(0))                 # Eq. 5 (differentiable in S)
        intra = F.relu((S - c.unsqueeze(0)).norm(dim=2) - self.m_intra).sum()
        dist = torch.cdist(c, c)
        off = ~torch.eye(self.M, dtype=torch.bool, device=S.device)
        inter = F.relu(self.m_inter - dist[off]).sum()
        self.center.copy_(c.detach())
        return intra + inter, intra, inter

    def train_step(self, it, xl, yl, unl):
        logits, y_eff, S, A = self.forward_all(xl)
        with torch.no_grad():
            k = torch.randint(0, self.M, (xl.shape[0],), device=xl.device)
            Ak = A.detach()[torch.arange(xl.shape[0], device=xl.device), k].unsqueeze(1)
            xa = self.drop(xl, Ak)                                                # ADDA
        logits_a = self.forward_all(xa, counterfactual=False)[0]                # no intervention on X_a
        L_S = F.cross_entropy(logits, yl) + F.cross_entropy(logits_a, yl)        # Eq. 10
        L_C = F.cross_entropy(y_eff, yl)                                          # Eq. 8
        L_N, intra, inter = self.non_overlap(S)
        loss = self.w1 * L_S + self.w2 * L_C + self.w3 * L_N                      # Eq. 9
        return loss, {'LS': L_S.item(), 'LC': L_C.item(), 'intra': intra.item(), 'inter': inter.item()}

    def logits(self, x):
        """CRM: average of the original, attention-cropped and attention-dropped predictions."""
        lg, _, _, A = self.forward_all(x, counterfactual=False)
        Am = A.mean(1, keepdim=True)
        lc = self.forward_all(self.crop(x, Am), counterfactual=False)[0]
        ld = self.forward_all(self.drop(x, Am), counterfactual=False)[0]
        return (lg + lc + ld) / 3

    def features(self, x):
        return self.forward_all(x, counterfactual=False)[2].flatten(1)
