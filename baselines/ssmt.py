"""SSMT / DT-SC (Zhang, Yang, Zu, Zhang, Wu, Zhou, Wang, "Judge Like a Real Doctor: Dual Teacher Sample Consistency
Framework for Semi-Supervised Medical Image Classification", IEEE TETCI 9(5):3364-3375, 2025), re-implemented from the
paper (arXiv 2411.03041; no official code exists) following the specification SSMT.md. The paper's full method DT-SC
(SCMT + SSMT) is implemented; label it "SSMT/DT-SC" in the table.

Faithful parts: one student and two EMA teachers - the sample-consistency teacher (decay 0.9) and the sample-scatter
teacher (decay 0.999), both updated every iteration in both phases. Two-phase schedule, scatter phase FIRST
(20% of the iterations = paper's 20/100 epochs; iterations 0-599 of 3,000), then consistency phase (80%):
 * scatter phase:     L_SS = CE(labeled) + lambda_SL * InfoNCE(q_i, k_i; memory bank), lambda_SL = 0.1, tau = 0.7,
   q = PreP(ProP(A)) of the student (asymmetric BYOL/MoCo-v3 head), k = ProP'(A'') of the scatter teacher;
 * consistency phase: L_SC = CE(labeled) + lambda_A * AL-c + lambda_R * RL-c, lambda_A = lambda_R = 1, SSMT switched
   off. AL-c = ||A/|A| - A'/|A'|||^2 (latent features, not softmax), RL-c = ||r - r'||^2 with r_k = A_hat . R_k over
   the Reference Sample Pool; R_i = 0.5 A_hat + 0.5 A'_hat (not re-normalised); consistency/scatter terms over all
   labeled + unlabeled samples of the batch; teacher sides and the pools are stop-gradient; no prediction-level MT loss,
   no pseudo-labels, no ramp-up. Adam lr 1e-4, constant. Both queues are FIFO and enqueued every iteration after the
   loss (so references are older than the current samples).

Ambiguities resolved as the spec recommends (INFERRED where the paper is silent):
 A1 both phase titles read "Sample Scatter Phase" and Alg. I line 10 says L_SS in the consistency branch: typo, we use
    L_SC there; A2 RSP enqueued per iteration (Alg. I line 16), not per epoch (Sec. III-B), filled from iteration 0;
 A3 two separate teachers with decays 0.9 / 0.999 (not one shared EMA), with SRC-MT's warm-up min(1-1/(t+1), decay);
 A4 no output-level consistency; A5 ProP = Linear(K,K)-BN-ReLU-Linear(K,128), PreP = Linear(128,512)-BN-ReLU-
    Linear(512,128), ProP' = EMA copy of ProP inside the scatter teacher, q and k L2-normalised, positive placed in the
    InfoNCE denominator (MoCo logits [pos, negs]), loss averaged over the batch; memory bank initialised with random
    unit vectors (MoCo) and fed teacher keys during the scatter phase only (moot afterwards, A6);
 A7 perturbations eta, eta', eta'' = three independent draws of the shared weak transform (flip + reflect-pad crop),
    one per network; dropout 0.2 before the classifier (SRC-MT DenseNet); Adam betas (0.9, 0.999), weight decay 5e-4
    (SRC-MT); the evaluated network is the student.
Declared deviations (shared protocol / dataset size): shared frozen ImageNet ResNet-101 body + trainable 1x1 reduction
to K = 512 (A = GAP of the reduced map) instead of CvT-13 / DenseNet-121; the teachers are EMA copies of the trainable
parts only (reduction, ProP), the frozen body is shared; RSP size = feature dim = 512 (paper's rule, 1024 there);
memory bank M = 1024 instead of 4096 (our training pool is ~1-1.5k images; 4096 would hold several stale keys of the
same image as false negatives); batch 16 labeled + 32 unlabeled (paper 16 + 48); 3,000 iterations; validation-based
checkpoint selection. Our near-duplicate clusters make some bank negatives false negatives; no cluster-aware masking
is added (not in the paper) - a stated limitation.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
from caustd import data as D
from .base import Method, Encoder, register, ema_


class LabeledViews(Dataset):
    """Labeled image -> (3 x 3 x H x W independent weak views, label, index)."""
    def __init__(self, frame, cache, tf, n=3, out=256):
        self.p, self.y = frame.path.tolist(), frame.label.astype(int).tolist()
        self.cache, self.tf, self.n, self.out = cache, tf, n, out

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC)
        return torch.stack([D.to_tensor3(self.tf(img), self.out) for _ in range(self.n)]), self.y[i], i


class UnlabeledViews(Dataset):
    """Unlabeled image -> tuple of 3 independent weak views."""
    def __init__(self, frame, cache, tf, n=3, out=256):
        self.p, self.cache, self.tf, self.n, self.out = frame.path.tolist(), cache, tf, n, out

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC)
        return tuple(D.to_tensor3(self.tf(img), self.out) for _ in range(self.n))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(True), nn.Linear(h, o))


@register('ssmt')
class SSMT(Method):
    needs_unlabeled = True
    n_unl_views = 3
    lr_schedule = 'constant'

    def build(self):
        K = int(self.opt('d_e', 512))
        self.K = K
        self.enc = Encoder(K, pretrained=not self.a.no_pretrained)
        self.drop = nn.Dropout(self.opt('drop', 0.2))
        self.cls = nn.Linear(K, 2)
        pdim = int(self.opt('proj_dim', 128))
        self.proj = mlp(K, K, pdim)                                  # ProP
        self.pred = mlp(pdim, int(self.opt('pred_hid', 512)), pdim)  # PreP (student only)
        # teachers: EMA copies of the trainable parts; frozen body shared
        self.sc_reduce = copy.deepcopy(self.enc.bb.reduce)           # sample-consistency teacher (decay 0.9)
        self.ss_reduce = copy.deepcopy(self.enc.bb.reduce)           # sample-scatter teacher (decay 0.999)
        self.ss_proj = copy.deepcopy(self.proj)                      # ProP'
        for m in (self.sc_reduce, self.ss_reduce, self.ss_proj):
            for p in m.parameters():
                p.requires_grad_(False)
        self.ema_sc, self.ema_ss = self.opt('ema_sc', 0.9), self.opt('ema_ss', 0.999)
        self.tau, self.lam_sl = self.opt('tau', 0.7), self.opt('lam_sl', 0.1)
        self.lam_a, self.lam_r, self.mix = self.opt('lam_a', 1.0), self.opt('lam_r', 1.0), self.opt('ref_alpha', 0.5)
        self.ss_iters = int(round(self.opt('ss_frac', 0.2) * self.a.iters))   # 600 of 3,000
        self.rsp_size = int(self.opt('rsp', K))
        self.M = int(self.opt('bank', 1024))
        self.register_buffer('rsp', torch.zeros(self.rsp_size, K))
        self.register_buffer('bank', F.normalize(torch.randn(self.M, pdim), dim=1))
        self.rsp_ptr = self.bank_ptr = 0
        self._pending = None

    # --- data: three independent weak views per sample (eta, eta', eta'')
    def labeled_dataset(self):
        return LabeledViews(self.ctx['S']['labeled'], self.ctx['cache'], self.ctx['weak'])

    def unlabeled_dataset(self):
        return UnlabeledViews(self.ctx['S']['unlabeled'], self.ctx['cache'], self.ctx['weak'])

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-4), betas=(0.9, 0.999), weight_decay=self.opt('wd', 5e-4))

    # --- networks
    def body(self, x):
        with torch.no_grad():
            return self.enc.bb.body(x)

    def feat(self, x):                                               # student absolute-location feature A
        return self.enc.bb.reduce(self.body(x)).mean((2, 3))

    def logits(self, x):
        return self.cls(self.drop(self.feat(x)))

    def features(self, x):
        return self.feat(x)

    def train_step(self, it, xl, yl, unl):
        nl = xl.shape[0]
        v1, v2, v3 = (torch.cat([xl[:, j], unl[j]]) for j in range(3))
        A = self.enc.bb.reduce(self.body(v1)).mean((2, 3))
        l_s = F.cross_entropy(self.cls(self.drop(A[:nl])).float(), yl)
        a = F.normalize(A.float(), dim=1)
        with torch.no_grad():
            ap = F.normalize(self.sc_reduce(self.body(v2)).mean((2, 3)).float(), dim=1)
        logs, k = {'ce': l_s.item()}, None
        if it < self.ss_iters:                                       # Sample Scatter Phase (SSMT)
            q = F.normalize(self.pred(self.proj(A)).float(), dim=1)
            with torch.no_grad():
                k = F.normalize(self.ss_proj(self.ss_reduce(self.body(v3)).mean((2, 3))).float(), dim=1)
            lg = torch.cat([(q * k).sum(1, keepdim=True), q @ self.bank.t()], 1) / self.tau
            l_sl = F.cross_entropy(lg, torch.zeros(len(q), dtype=torch.long, device=q.device))
            loss = l_s + self.lam_sl * l_sl
            logs.update(sl=l_sl.item(), phase=0)
        else:                                                        # Sample Consistency Phase (SCMT)
            l_al = ((a - ap) ** 2).sum(1).mean()
            r, rp = a @ self.rsp.t(), ap @ self.rsp.t()
            l_rl = ((r - rp) ** 2).sum(1).mean()
            loss = l_s + self.lam_a * l_al + self.lam_r * l_rl
            logs.update(al=l_al.item(), rl=l_rl.item(), phase=1)
        self._pending = (self.mix * a.detach() + (1 - self.mix) * ap, k)   # enqueued after the optimiser step
        return loss, logs

    @torch.no_grad()
    def _enqueue(self, buf, ptr, x):
        n = len(buf)
        x = x[-n:]
        idx = (torch.arange(len(x), device=buf.device) + ptr) % n
        buf[idx] = x.to(buf.dtype)
        return (ptr + len(x)) % n

    def after_step(self, it):
        R, k = self._pending
        self.rsp_ptr = self._enqueue(self.rsp, self.rsp_ptr, R)
        if k is not None:
            self.bank_ptr = self._enqueue(self.bank, self.bank_ptr, k)
        self._pending = None
        t = it                                                       # SRC-MT warm-up: min(1 - 1/(t+1), decay)
        ema_(self.sc_reduce, self.enc.bb.reduce, min(1 - 1 / (t + 1), self.ema_sc))
        m_ss = min(1 - 1 / (t + 1), self.ema_ss)
        ema_(self.ss_reduce, self.enc.bb.reduce, m_ss)
        ema_(self.ss_proj, self.proj, m_ss)
