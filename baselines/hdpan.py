"""HD-PAN (Zhang, Li, Liu, Li, IEEE JBHI 28(3):1575-1586, 2024), re-implemented from the paper (arXiv 2405.04295)
and the official code (github.com/wmh12138/Paper_Code, train/HD_PAN_*.ipynb, 'pan' branch) following the specification HDPAN.md.

Positive-unlabeled (PU) learning. P = the PCOM+ (label 1) images of the fixed labeled split; U = every other training
image with its label hidden (the unlabeled split PLUS the labeled negatives), i.e. the code's overlap=False setting.
HD-PAN therefore never sees a negative label (it uses roughly half the label information the other baselines get;
footnote this in the table). Validation-based selection and test evaluation are the harness's, unchanged.

Faithful parts (code version, spec section 3): two independent networks, discriminator D and classifier C, each with
a sigmoid output; per-sample Hoelder pseudo-divergence h_i between (D, 1-D) and the inverted (1-C, C) with exponent
alpha=1.8 and conjugate beta=alpha/(alpha-1), used ONLY to keep the k=floor(rho*n_u) unlabeled samples with the
smallest h (rho=0.7 is the paper's "lr 0.4-0.8", which is the code's keep-ratio); PAN objective
V = sum_P log(D+eps) + sum_{U[:n_p]} max(log(1-D+eps) - log(1-mean D_U[:n_p] (detached)), 0)
    + lambda * sum_S (log(1-C+eps) - log(C+eps)) (2D-1),  eps=1e-2, lambda=1e-4;
per iteration one D step (gradient ascent on V, fresh forward) then one C step (descent on V with a fresh forward
through the updated D, D fixed); two Adam optimisers lr 1e-4, betas (0.5, 0.999), weight decay 1e-3, constant lr
(the code's step decay is never called); no augmentation (deterministic resize/normalise only); no class prior;
inference = C(x) only (D discarded), P(PCOM+) = sigmoid output of C.

Declared deviations (shared protocol, spec section 6):
 * backbone: shared frozen ImageNet ResNet-101 body (run once per iteration, no_grad, eval-mode BN) instead of the
   paper's raw-pixel MLP/CNN. D and C each own a trainable head Conv1x1(2048->512)+BN+ReLU -> GAP ->
   Linear(512,256)-BN1d-LeakyReLU(0.2)-Dropout(0.3)-Linear(256,1) (the paper's MLP after the reduction);
   the shared Encoder's own 1x1 reduction is not used;
 * BN batching (joint_bn=1): D and C are run on the concatenated P+U batch in one forward, so BatchNorm statistics
   are shared, as with the code's single mixed PuDataIterator batch. Separate P / U forwards (joint_bn=0, the spec
   pseudo-code) let D separate the batches by their per-batch BN statistics: on PCOSGen fold 0, Dp went to 1, C
   collapsed and val bAcc stayed at 0.60 for all 3,000 iterations (vs 0.78 with shared BN);
 * batching: 16 P + 32 U per iteration (harness L16/U32) instead of a 64-sample batch mixed in proportion to the
   pool sizes; U[:n_p] = the first 16 (random, batch is shuffled) of the 32 U samples, k = floor(0.7*32) = 22;
 * budget/selection: 3,000 iterations (one D step + one C step each), checkpoint selected on validation
   cluster-weighted balanced accuracy, not the official code's test-set early stopping / best-of-run reporting;
 * the harness's global grad-norm clip (5.0) applies to the C step (loss2 is scaled by 1e-4, so it never binds);
   the D step, done inside train_step with its own optimiser, is unclipped as in the code.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
from caustd import data as D_
from .base import Method, Encoder, register


class Head(nn.Module):
    """Conv1x1(2048->d_e)+BN+ReLU -> GAP -> paper MLP -> 1 logit (pre-sigmoid)."""
    def __init__(self, d_e=512, hid=256, drop=0.3):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(2048, d_e, 1, bias=False), nn.BatchNorm2d(d_e), nn.ReLU(True))
        self.mlp = nn.Sequential(nn.Linear(d_e, hid), nn.BatchNorm1d(hid), nn.LeakyReLU(0.2), nn.Dropout(drop),
                                 nn.Linear(hid, 1))

    def feat(self, f):
        return self.reduce(f).mean((2, 3))

    def forward(self, f):
        return self.mlp(self.feat(f)).squeeze(1)


class PlainSet(Dataset):
    """Deterministic resize/normalise, no augmentation, labels hidden: returns a 1-tuple (x,)."""
    def __init__(self, frame, cache, out=256):
        self.p, self.cache, self.out = frame.path.tolist(), cache, out

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return (D_.to_tensor3(self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC), self.out),)


@register('hdpan')
class HDPAN(Method):
    needs_unlabeled = True
    n_unl_views = 1
    lr_schedule = 'constant'

    def build(self):
        self.alpha = self.opt('alpha', 1.8)
        self.beta = self.alpha / (self.alpha - 1)
        self.rho, self.lam, self.eps = self.opt('rho', 0.7), self.opt('lam', 1e-4), self.opt('eps', 1e-2)
        d_e, hid, drop = int(self.opt('d_e', 512)), int(self.opt('hid', 256)), self.opt('drop', 0.3)
        self.joint = bool(int(self.opt('joint_bn', 1)))
        self.enc = Encoder(d_e, pretrained=not self.a.no_pretrained)
        del self.enc.bb.reduce                                     # D and C have their own reductions
        self.D = Head(d_e, hid, drop)
        self.C = Head(d_e, hid, drop)
        S = self.ctx['S']
        lab = S['labeled']
        self.lab_frame = lab[lab.label == 1]                       # P: labeled positives only
        self.U_frame = pd.concat([S['unlabeled'], lab[lab.label == 0]])   # U: everything else, labels hidden
        print(f'[hdpan] PU sets: |P| = {len(self.lab_frame)}, |U| = {len(self.U_frame)} '
              f'({len(lab) - len(self.lab_frame)} labeled negatives moved to U, label hidden)', flush=True)

    # --- data: no augmentation (paper/code use none)
    def labeled_dataset(self):
        return D_.LabeledSet(self.lab_frame, self.ctx['cache'], None)

    def unlabeled_dataset(self):
        return PlainSet(self.U_frame, self.ctx['cache'])

    # --- two Adam optimisers; the harness one steps C, D is stepped inside train_step
    def _adam(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-4), betas=(self.opt('beta1', 0.5), 0.999),
                                weight_decay=self.opt('wd', 1e-3))

    def make_optimizer(self, params):
        self.optD = self._adam(self.D.parameters())
        return self._adam(self.C.parameters())

    def body(self, x):
        with torch.no_grad():
            return self.enc.bb.body(x)

    def holder(self, Du, Cu):
        """Per-sample Hoelder pseudo-divergence between (D,1-D) and the inverted (1-C, C); selection only."""
        a, b = self.alpha, self.beta
        Du, Cu = Du.detach().float().clamp(1e-6, 1 - 1e-6), Cu.detach().float().clamp(1e-6, 1 - 1e-6)
        num = Du * (1 - Cu) + (1 - Du) * Cu
        den = (Du ** a + (1 - Du) ** a) ** (1 / a) * (Cu ** b + (1 - Cu) ** b) ** (1 / b)
        return -torch.log(num / den)

    def objective(self, fp, fu, detach_D, detach_C):
        n_p = len(fp)
        if self.joint:                                             # one forward on the mixed P+U batch (shared BN)
            f = torch.cat([fp, fu])
            Dall = torch.sigmoid(self.D(f).float())
            Dp, Du = Dall[:n_p], Dall[n_p:]
            Cu = torch.sigmoid(self.C(f).float())[n_p:]
        else:                                                      # separate P / U forwards (separate BN stats)
            Dp = torch.sigmoid(self.D(fp).float())
            Du = torch.sigmoid(self.D(fu).float())
            Cu = torch.sigmoid(self.C(fu).float())
        if detach_D:
            Dp, Du = Dp.detach(), Du.detach()
        if detach_C:
            Cu = Cu.detach()
        eps = self.eps
        idx = torch.topk(self.holder(Du, Cu), max(1, int(self.rho * len(Du))), largest=False).indices
        Duh = Du[:n_p]
        loss1 = torch.log(Dp + eps).sum() + torch.clamp(
            torch.log(1 - Duh + eps) - torch.log(1 - Duh.detach().mean()), min=0).sum()
        loss2 = self.lam * ((torch.log(1 - Cu[idx] + eps) - torch.log(Cu[idx] + eps)) * (2 * Du[idx] - 1)).sum()
        self._Cu = Cu.detach()
        return loss1 + loss2, loss1, loss2, Dp, Du

    def train_step(self, it, xl, yl, unl):
        fp, fu = self.body(xl), self.body(unl[0])
        # 1) D step: gradient ascent on V (C fixed)
        V, l1, l2, Dp, Du = self.objective(fp, fu, detach_D=False, detach_C=True)
        self.optD.zero_grad(set_to_none=True)
        (-V).backward()
        self.optD.step()
        self.optD.zero_grad(set_to_none=True)                      # keep D grads out of the harness's clip norm
        # 2) C step: fresh forward through the updated D, descent on V (D fixed); stepped by the harness optimiser
        Vc, l1c, l2c, _, _ = self.objective(fp, fu, detach_D=True, detach_C=False)
        return Vc, {'V_D': V.item(), 'loss1': l1c.item(), 'loss2': l2c.item(),
                    'Dp': Dp.mean().item(), 'Du': Du.mean().item(), 'Cu': self._Cu.mean().item(),
                    'Cu_min': self._Cu.min().item(), 'Cu_max': self._Cu.max().item()}

    def logits(self, x):
        z = self.C(self.body(x))                                   # softmax([0, z])[1] = sigmoid(z) = C(x)
        return torch.stack([torch.zeros_like(z), z], 1)

    def features(self, x):
        return self.C.feat(self.body(x))
