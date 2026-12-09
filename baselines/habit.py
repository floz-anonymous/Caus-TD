"""HABIT (Yang, Chen, Yuan, "Hierarchical Bias Mitigation for Semi-Supervised Medical Image Classification",
IEEE TMI 42(8):2200-2210, 2023). Re-implemented from the FULL PAPER (baselines/papers/1 HABIT.pdf); the item-by-item
check is in the original paper. Page numbers below are journal pages (PDF page = journal - 2199).

What the paper specifies and this file implements:
 * Pipeline (Sec. III, p.2202-2203, Fig. 2): weak view -> pseudo-label q = argmax, mask max >= tau; consistency loss
   on the student's strong view; momentum teacher (EMA) that produces the pseudo-labels ("generate more reliable
   pseudo labels", p.2205) and is the ONLY network used at inference, ensembling the CNN and permutator branches
   (Sec. III-D, p.2205).
 * MRNet (Sec. III-A, Eq. 1-3, Fig. 3): per MR-block i a CNN stage and a permutator (MLP-Mixer, p.2206) stage on 16x16
   patch tokens (linear patch projection to C dims), joined by
   CNN-guided reconciliation  W_M = Reshape(f_m(z_c)),  z_m <- z_m + GELU(LN(f_RM(z_m, W_M)))          (Eq. 1-2)
   permutator-guided reconcil. W_C = Reshape(f_c(z_m)),  z_c <- z_c + Conv(BN(f_RC(z_c, W_C)))         (Eq. 3)
   f_RM / f_RC take the two inputs concatenated (token-wise Linear / 1x1 conv); each branch has a classifier; the
   prediction ensembles the two branches (mean of softmax).
 * RFC (Sec. III-B, Eq. 4-6): Tukey ladder-of-powers transform of the features, per-class mean/covariance of the
   weak- and strong-view features of unlabeled samples (class = pseudo-label), recalibrated strong distribution
   mu^ = (1-eta1) mu_s + eta1 w mu_w, Sigma^ = (1-eta2) Sigma_s + eta2 w Sigma_w, eta1 = 2[1-sigmoid(||mu_s-mu_w||)],
   eta2 = 2[1-sigmoid(||Sigma_s-Sigma_w||^2)]; N^_k = max_j N_j - N_k features (N = selected pseudo-labels per class)
   drawn from N(mu^_k, Sigma^_k) and fed to the classifier with label k inside L_con (Sec. III-D: "strong-augmented
   samples drawn from both original ones and compensated ones via RFC").
 * CMH (Sec. III-C, Eq. 7-9): block-wise momentum m_b = m0 * sigma(mean_i sqrt(dgamma_i^2 + dbeta_i^2)) from the
   final BN of each CNN block (Eq. 7), times sigma(mean over muB of 1[max q_w >= tau] H(q_w, q_s)) (Eq. 8);
   theta_b <- m_b theta_b + (1 - m_b) theta_b(student) (Eq. 9).
 * Loss L = L_s + lambda L_con, L_con = 1/(muB) sum 1[max q >= tau] H(q, g_s(f_s(u, A_s))) (Eq. 10), lambda = 1,
   tau = 0.95 (p.2206, Sec. V-B). SGD lr 1e-3, momentum 0.9, wd 5e-4 except the permutator branch (no wd) (p.2206).
   Weak aug = rotation +-10 deg + translation 0.1; strong = RandAugment (p.2206).

Interpretations where the paper is under-specified (all documented in HABIT_verification.md):
 * f_RM / f_RC inputs concatenated; R_C = 1x1 f_RC -> BN -> 1x1 Conv (last conv zero-initialised so training starts
   from the pretrained CNN features); f_m pools the CNN map to the 16x16 token grid, f_c resizes tokens to the CNN map.
 * Eq. 7 "weak/strong augmentation path" BN parameters = student vs momentum teacher (the paper's two paths in Fig. 2
   and "consistency between student and teacher networks", p.2201); with one BN set per network this is the only
   computable reading. sigma (unspecified "normalization function") = min(1, x / running mean of x) per term, so m
   stays <= m0 and shrinks when the current discrepancy is below its running level (reliable pseudo-labels ->
   smaller momentum, p.2205). If no unlabeled sample passes tau, the Eq. 8 factor is 1. Non-block parameters (patch
   embedding, reduction, heads) use m0 * Eq. 8 factor.
 * Eq. 5 omega_k = MEAN (not sum) of max(q) over class-k samples (a sum would rescale the mean by N_k); Tukey
   lambda = 0.5 (Yang et al. 2021 default, signed power for signed features), samples are mapped back to feature space
   by the inverse transform; class statistics come from a FIFO memory of the last rfc_q = 256 samples per class
   (a 32-sample batch cannot give a 512-d covariance); compensation starts once each class has >= 16 samples.
 * Pseudo-labels from the momentum teacher (Fig. 2 / p.2205), each branch trained on the shared pseudo-label.
 * Base EMA m0 = 0.999, Nesterov, cos(7 pi t / 16 T) schedule without warm-up and gradient value clipping at 1.0:
   not in the paper; taken from the authors' released predecessor code (TEAR, Train_TEAR.py). Strong aug details
   (pad-crop, flip, RandAugment(2,10), Cutout 16 px @128) from the official HABIT repo loader; Cutout scaled to 32 px.

Remaining deviations (shared protocol / compressed schedule):
 * Backbones: CNN branch = frozen ImageNet ResNet-101 stages layer1-4 (instead of trainable DenseNet-121); only the
   reconciliation modules, the shared 1x1 reduction (2048->512) and the heads are trained in that branch; gradients
   flow THROUGH the frozen stages to earlier R_C modules. Permutator branch = trainable MLP-Mixer from pixels
   (16x16 patches -> 256 tokens of dim 256, 2 mixer layers per MR-block = 8 layers), as in the paper.
 * 256-px inputs (paper 128), 3,000 iterations (paper 200 epochs, batch 128), labeled 16 / unlabeled 32 (mu = 2,
   paper 3), harness validation selection on the teacher. EMA warm-up m <- min(m, 1 - 1/(t+1)) (Tarvainen) so the
   teacher is usable within 3,000 iterations.
 * Distribution alignment (in TEAR, not in the paper) is OFF by default (--opt da=1 re-enables it).
Ablation: --opt mrnet=0 (CNN branch only) / rfc=0 / cmh=0 (plain EMA with m0)."""
import copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from caustd import data as D
from .base import Method, Encoder, register


# ----------------------------------------------------------------------------------------------- data
def cutout(t, size):
    """Cutout on a normalised CxHxW tensor: one size x size square (centre uniform, clipped) set to 0 (= mean)."""
    if size <= 0:
        return t
    H, W = t.shape[-2:]
    cy, cx = int(torch.randint(H, (1,))), int(torch.randint(W, (1,)))
    y0, y1 = max(0, cy - size // 2), min(H, cy + size // 2)
    x0, x1 = max(0, cx - size // 2), min(W, cx + size // 2)
    t = t.clone()
    t[:, y0:y1, x0:x1] = 0
    return t


class TwoViewSet(D.UnlabeledSet):
    """(weak, strong + Cutout)."""
    def __init__(self, frame, cache, weak, strong, cut, out=256):
        super().__init__(frame, cache, weak, strong, out=out)
        self.cut = cut

    def __getitem__(self, i):
        _, p = self.items[i]
        img = self.cache.get(p).resize((self.out, self.out), D.Image.BICUBIC)
        return D.to_tensor3(self.weak(img), self.out), cutout(D.to_tensor3(self.strong(img), self.out), self.cut)


# ----------------------------------------------------------------------------------------------- MRNet
class MixerLayer(nn.Module):
    """MLP-Mixer layer (Tolstikhin et al. 2021): token-mixing MLP + channel-mixing MLP, pre-LN, residual."""
    def __init__(self, n_tok, dim, tok_hid, ch_hid):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tok = nn.Sequential(nn.Linear(n_tok, tok_hid), nn.GELU(), nn.Linear(tok_hid, n_tok))
        self.ch = nn.Sequential(nn.Linear(dim, ch_hid), nn.GELU(), nn.Linear(ch_hid, dim))

    def forward(self, x):                                        # B x N x C
        x = x + self.tok(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ch(self.n2(x))


def to_grid(z, g):
    """Resample a B x C x h x w map to g x g (average-pool when larger, bilinear when smaller)."""
    if z.shape[-1] == g:
        return z
    if z.shape[-1] > g:
        return F.adaptive_avg_pool2d(z, g)
    return F.interpolate(z, size=(g, g), mode='bilinear', align_corners=False)


class MRBlock(nn.Module):
    """One MR-block (Fig. 3): permutator stage + reconciliation modules R_M (Eq. 1-2) and R_C (Eq. 3) around a frozen
    CNN stage that is passed in at call time."""
    def __init__(self, cc, dim, n_tok, depth, tok_hid, ch_hid):
        super().__init__()
        self.perm = nn.ModuleDict(dict(
            mix=nn.Sequential(*[MixerLayer(n_tok, dim, tok_hid, ch_hid) for _ in range(depth)]),
            f_m=nn.Linear(cc, dim),                               # W_M = Reshape(f_m(z_c))
            f_rm=nn.Linear(2 * dim, dim),                         # f_RM(z_m, W_M)
            ln=nn.LayerNorm(dim)))
        self.cnn = nn.ModuleDict(dict(
            f_c=nn.Linear(dim, cc),                               # W_C = Reshape(f_c(z_m))
            f_rc=nn.Conv2d(2 * cc, cc, 1, bias=False),            # f_RC(z_c, W_C)
            bn=nn.BatchNorm2d(cc),                                # final BN of the block (used by CMH, Eq. 7)
            conv=nn.Conv2d(cc, cc, 1)))
        nn.init.zeros_(self.cnn['conv'].weight); nn.init.zeros_(self.cnn['conv'].bias)
        self.g = int(round(n_tok ** 0.5))

    def forward(self, stage, zc, zm):
        zc = stage(zc)                                            # frozen CNN stage (grad flows through)
        zm = self.perm['mix'](zm)
        B, Cc, h, w = zc.shape
        wm = self.perm['f_m'](to_grid(zc, self.g).flatten(2).transpose(1, 2))           # B x N x C
        zm = zm + F.gelu(self.perm['ln'](self.perm['f_rm'](torch.cat([zm, wm], -1))))  # Eq. 1-2
        wc = self.cnn['f_c'](zm).transpose(1, 2).reshape(B, Cc, self.g, self.g)
        wc = to_grid(wc, h)
        zc = zc + self.cnn['conv'](self.cnn['bn'](self.cnn['f_rc'](torch.cat([zc, wc], 1))))  # Eq. 3
        return zc, zm


class MRNet(nn.Module):
    """Trainable part of MRNet; the frozen ResNet-101 stem/stages are passed to forward() (not registered here, so
    the momentum teacher copies only trainable modules)."""
    def __init__(self, reduce, d=512, dim=256, depth=2, use_perm=True, n_cls=2, img=256, patch=16,
                 tok_hid=128, ch_hid=1024):
        super().__init__()
        self.reduce, self.use_perm = reduce, use_perm
        self.head_c = nn.Linear(d, n_cls)
        if use_perm:
            n_tok = (img // patch) ** 2
            self.perm_embed = nn.Conv2d(3, dim, patch, patch)     # 16x16 patches -> C-dim tokens (linear projection)
            self.blocks = nn.ModuleList([MRBlock(c, dim, n_tok, depth, tok_hid, ch_hid)
                                         for c in (256, 512, 1024, 2048)])
            self.perm_norm = nn.LayerNorm(dim)
            self.head_m = nn.Linear(dim, n_cls)

    def forward(self, x, stem, stages):
        if not self.use_perm:
            with torch.no_grad():
                f = stages[3](stages[2](stages[1](stages[0](stem(x)))))
            gc = self.reduce(f).mean((2, 3))
            zc = self.head_c(gc)
            return dict(zc=zc, gc=gc, zm=None, gm=None, logits=zc)
        with torch.no_grad():
            zc = stem(x)
        zm = self.perm_embed(x).flatten(2).transpose(1, 2)
        for blk, st in zip(self.blocks, stages):
            zc, zm = blk(st, zc, zm)
        gc = self.reduce(zc).mean((2, 3))
        gm = self.perm_norm(zm).mean(1)
        zc_, zm_ = self.head_c(gc), self.head_m(gm)
        p = 0.5 * (torch.softmax(zc_.float(), 1) + torch.softmax(zm_.float(), 1))   # branch ensemble
        return dict(zc=zc_, gc=gc, zm=zm_, gm=gm, logits=p.clamp_min(1e-8).log())


class _View(nn.Module):
    """Inference wrapper (frozen body + one MRNet copy). Not registered as a submodule (no duplicated state)."""
    def __init__(self, enc, net):
        super().__init__()
        b = enc.bb.body
        self.stem, self.stages, self.net = b[:4], nn.ModuleList([b[4], b[5], b[6], b[7]]), net

    def out(self, x):
        return self.net(x, self.stem, self.stages)

    def logits(self, x):
        return self.out(x)['logits']

    def features(self, x):
        o = self.out(x)
        return o['gc'] if o['gm'] is None else torch.cat([o['gc'], o['gm']], 1)


def tukey(x, lam):
    return x.sign() * x.abs().pow(lam)


def tukey_inv(y, lam):
    return y.sign() * y.abs().pow(1.0 / lam)


# ----------------------------------------------------------------------------------------------- method
@register('habit')
class HABIT(Method):
    needs_unlabeled = True
    n_unl_views = 2

    def build(self):
        o = self.opt
        self.tau, self.lam = o('tau', 0.95), o('lambda', 1.0)
        self.m0 = o('ema', 0.999)
        self.use_da, self.da_len = bool(o('da', 0, int)), o('da_len', 32, int)
        self.use_rfc, self.use_cmh = bool(o('rfc', 1, int)), bool(o('cmh', 1, int))
        self.tk, self.rfc_q, self.rfc_min = o('tukey', 0.5), o('rfc_q', 256, int), o('rfc_min', 16, int)
        self.clip = o('clip_value', 1.0)
        self.cut = o('cutout', 32, int)
        self.enc = Encoder(512, pretrained=not self.a.no_pretrained)
        dim = o('perm_dim', 256, int)
        self.net = MRNet(self.enc.bb.reduce, 512, dim, o('perm_depth', 2, int), use_perm=bool(o('mrnet', 1, int)))
        self.ema = copy.deepcopy(self.net)                      # momentum teacher (excluded from the optimizer)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        object.__setattr__(self, '_tview', _View(self.enc, self.ema))
        object.__setattr__(self, '_sview', _View(self.enc, self.net))
        self.register_buffer('da_q', torch.full((self.da_len, 2), 0.5))
        self.register_buffer('da_n', torch.zeros((), dtype=torch.long))
        self.dims = [512] + ([dim] if self.net.use_perm else [])
        for k, d in enumerate(self.dims):                       # RFC memory per branch: weak / strong feats + conf
            self.register_buffer(f'qw{k}', torch.zeros(2, self.rfc_q, d))
            self.register_buffer(f'qs{k}', torch.zeros(2, self.rfc_q, d))
            self.register_buffer(f'qc{k}', torch.zeros(2, self.rfc_q))
            self.register_buffer(f'qn{k}', torch.zeros(2, dtype=torch.long))
        if self.clip > 0:                                       # TEAR: clip_grad_value_(1.0)
            for p in self.net.parameters():
                if p.requires_grad:
                    p.register_hook(lambda g, c=self.clip: g.clamp(-c, c))
        T_ = self.a.iters
        self.lr_lambda = lambda it: math.cos(7 * math.pi * min(it, T_) / (16 * T_))
        self.x_pred, self.run = None, {}                        # CMH Eq. 8 term; running means for sigma()
        # paper (p.2206): weak = rotation +-10 deg + translation 0.1; strong = RandAugment (official loader:
        # pad-crop + flip + RandAugment(2,10), then Cutout 16 px @128 -> 32 px @256)
        self.tf_weak = T.RandomAffine(degrees=10, translate=(0.1, 0.1))
        self.tf_strong = T.Compose([T.RandomCrop(256, padding=8, padding_mode='reflect'), T.RandomHorizontalFlip(),
                                    T.RandAugment(num_ops=2, magnitude=10)])

    # ---- data / optimisation hooks
    def labeled_dataset(self):
        return D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], self.tf_weak)

    def unlabeled_dataset(self):
        return TwoViewSet(self.ctx['S']['unlabeled'], self.ctx['cache'], self.tf_weak, self.tf_strong, self.cut)

    def make_optimizer(self, params):
        ids = {id(p) for p in params}
        decay, no_decay = [], []
        for n, p in self.net.named_parameters():
            if id(p) not in ids:
                continue                                        # permutator branch: no weight decay (p.2206)
            (no_decay if (n.startswith('perm_') or '.perm.' in n or n.startswith('head_m')) else decay).append(p)
        assert len(decay) + len(no_decay) == len(ids), 'unassigned trainable parameters'
        return torch.optim.SGD([dict(params=decay, weight_decay=self.opt('wd', 5e-4)),
                                dict(params=no_decay, weight_decay=0.0)],
                               lr=self.opt('lr', 1e-3), momentum=0.9, nesterov=True)

    def train(self, mode=True):
        super().train(mode)
        self.ema.eval()                                         # teacher always in inference mode
        return self

    # ---- model
    def logits(self, x):
        return self._sview.logits(x)

    def features(self, x):
        return self._sview.features(x)

    def eval_model(self):
        return self._tview                                      # inference: momentum teacher only (p.2205)

    # ---- RFC
    def _push(self, k, c, fw, fs, conf):
        qw, qs, qc, qn = (getattr(self, f'{n}{k}') for n in ('qw', 'qs', 'qc', 'qn'))
        n = len(fw)
        if n == 0:
            return
        n = min(n, self.rfc_q)
        fw, fs, conf = fw[-n:], fs[-n:], conf[-n:]
        qw[c] = torch.cat([qw[c][n:], fw]); qs[c] = torch.cat([qs[c][n:], fs]); qc[c] = torch.cat([qc[c][n:], conf])
        qn[c] = min(int(qn[c]) + n, self.rfc_q)

    def _sample(self, k, c, n):
        """n features from the recalibrated strong-view Gaussian of class c (Eq. 4-6), in feature space."""
        qw, qs, qc, qn = (getattr(self, f'{n_}{k}') for n_ in ('qw', 'qs', 'qc', 'qn'))
        N = int(qn[c])
        Xw, Xs = tukey(qw[c][-N:], self.tk), tukey(qs[c][-N:], self.tk)
        mu_w, mu_s = Xw.mean(0), Xs.mean(0)
        Aw, As = (Xw - mu_w) / math.sqrt(N - 1), (Xs - mu_s) / math.sqrt(N - 1)   # Sigma = A^T A (Eq. 4)
        omega = qc[c][-N:].mean()
        eta1 = 2 * (1 - torch.sigmoid((mu_s - mu_w).norm()))
        dS = As.T @ As - Aw.T @ Aw
        eta2 = 2 * (1 - torch.sigmoid((dS ** 2).sum()))
        mu = (1 - eta1) * mu_s + eta1 * omega * mu_w                                    # Eq. 5
        z1, z2 = torch.randn(n, N, device=mu.device), torch.randn(n, N, device=mu.device)
        y = mu + (1 - eta2).clamp_min(0).sqrt() * (z1 @ As) + (eta2 * omega).clamp_min(0).sqrt() * (z2 @ Aw)
        return tukey_inv(y, self.tk), float(eta1), float(eta2)

    # ---- training
    def train_step(self, it, xl, yl, unl):
        uw, us = unl
        B, U = len(xl), len(uw)
        sv, tv = self._sview, self._tview
        out = sv.out(torch.cat([xl, uw, us]))
        two = self.net.use_perm
        zs = [out['zc'].float()] + ([out['zm'].float()] if two else [])
        gs = [out['gc'].float()] + ([out['gm'].float()] if two else [])
        heads = [self.net.head_c] + ([self.net.head_m] if two else [])

        l_s = sum(F.cross_entropy(z[:B], yl) for z in zs) / len(zs)

        with torch.no_grad():                                   # pseudo-labels from the momentum teacher
            p = torch.softmax(tv.out(uw)['logits'].float(), 1)
            if self.use_da:
                self.da_q[self.da_n % self.da_len] = p.mean(0); self.da_n += 1
                q = self.da_q[:min(int(self.da_n), self.da_len)].mean(0)
                p = p / q; p = p / p.sum(1, keepdim=True)
            conf, yhat = p.max(1)
            mask = (conf >= self.tau).float()

        l_con, n_syn, etas = 0., 0, []
        n_k = torch.bincount(yhat[mask.bool()], minlength=2)
        for k, (z, g, head) in enumerate(zip(zs, gs, heads)):
            lk = (F.cross_entropy(z[B + U:], yhat, reduction='none') * mask).sum()
            if self.use_rfc:
                with torch.no_grad(), torch.autocast(self.dev.type, enabled=False):
                    gw, gst = g[B:B + U].detach().float(), g[B + U:].detach().float()
                    for c in (0, 1):
                        sel = yhat == c                         # D_k: unlabeled samples of (pseudo-)class k
                        self._push(k, c, gw[sel], gst[sel], conf[sel])
                    syn, tgt = [], []
                    if (getattr(self, f'qn{k}') >= max(self.rfc_min, 2)).all():
                        for c in (0, 1):
                            n = int(n_k.max() - n_k[c])         # N^_k = max_j N_j - N_k
                            if n > 0:
                                f, e1, e2 = self._sample(k, c, n)
                                syn.append(f); tgt.append(torch.full((n,), c, device=f.device, dtype=torch.long))
                                etas.append((e1, e2))
                if syn:
                    lk = lk + F.cross_entropy(head(torch.cat(syn).to(z.dtype)).float(), torch.cat(tgt),
                                              reduction='sum')
                    n_syn += sum(len(s) for s in syn)
            l_con = l_con + lk / U / len(zs)                    # 1/(mu B) normalisation (Eq. 10)

        loss = l_s + self.lam * l_con
        with torch.no_grad():                                   # CMH Eq. 8 term: masked H(q_w, q_s)
            ps = torch.softmax(out['logits'][B + U:].float(), 1)
            if mask.sum() > 0:
                self.x_pred = float((-(p * ps.clamp_min(1e-8).log()).sum(1) * mask).sum() / U)
            else:
                self.x_pred = None
        logs = {'s': l_s.item(), 'con': float(torch.as_tensor(l_con).detach()), 'mask': mask.mean().item(), 'n_syn': n_syn}
        if etas:
            logs['eta1'] = sum(e[0] for e in etas) / len(etas); logs['eta2'] = sum(e[1] for e in etas) / len(etas)
        return loss, logs

    def _sigma(self, key, x):
        """CMH normalisation: min(1, x / running mean of x)."""
        r = self.run.get(key)
        r = x if r is None else 0.99 * r + 0.01 * x
        self.run[key] = r
        return 1.0 if r <= 1e-12 else min(1.0, x / r)

    @torch.no_grad()
    def after_step(self, it):
        warm = 1 - 1 / (it + 1)                                 # EMA warm-up (Tarvainen & Valpola)
        if not self.use_cmh:
            m_glob, m_blk = self.m0, None
        else:
            sp = 1.0 if self.x_pred is None else self._sigma('pred', self.x_pred)   # Eq. 8 factor
            m_glob = self.m0 * sp
            m_blk = []
            if self.net.use_perm:
                for b, (bs, bt) in enumerate(zip(self.net.blocks, self.ema.blocks)):    # Eq. 7 (final BN of block b)
                    s, t = bs.cnn['bn'], bt.cnn['bn']
                    d = ((s.weight - t.weight) ** 2 + (s.bias - t.bias) ** 2).sqrt().mean().item()
                    m_blk.append(self.m0 * self._sigma(f'bn{b}', d) * sp)
            self.cmh_m = [m_glob] + m_blk
        for (n, pt), ps in zip(self.ema.named_parameters(), self.net.parameters()):
            m = m_glob
            if m_blk and n.startswith('blocks.'):
                m = m_blk[int(n.split('.')[1])]
            m = min(m, warm)                                    # Eq. 9
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for bt, bs in zip(self.ema.buffers(), self.net.buffers()):
            bt.copy_(bs)
