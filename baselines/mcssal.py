"""MCSSAL (Xie, Geng, Zhang, Li, Dong, Wu, Tang, Hong, "Multi-resolution consistency semi-supervised active
learning framework for histopathology image classification", Expert Systems with Applications 259:125266, 2025).
Re-implemented from the FULL PAPER (baselines/papers/7 MCSSAL.pdf); item-by-item check in
the original paper. Page numbers = article pages 1-13.

What the paper specifies and this file implements:
 * SSL core = FlexMatch (Sec. 3.3, p.5): curriculum pseudo-labelling, Eq. (3.3)-(3.5): sigma_t(c) = number of unlabeled
   samples whose (latest) prediction is confident (>= tau) and of class c, beta_t(c) = sigma_t(c) / max sigma_t,
   T_t(c) = beta_t(c) * tau, tau = 0.95 (p.6); hard pseudo-labels.
 * L_s (Eq. 3.1) = CE on the weakly perturbed labeled image.
 * Multi-resolution: the strongly perturbed image is RESIZED to n = 3 resolutions with size ratio 1 : 0.75 : 0.5
   (p.5) -> 256 / 192 / 128 px here (same field of view).
 * L_u (Eq. 3.6) = 1/Bu 1/n sum_r sum_u 1[max p_w >= T_t(c)] CE(pseudo-label, F(A_s(u^r))).
 * L_ms (Eq. 3.7) = 1/Bu 1/n sum_u sum_a sum_b ||F(A_s(u^a)) - F(A_s(u^b))||^2 (all ordered pairs, no mask).
 * L = L_s + lambda1 L_u + lambda2 L_ms (Eq. 3.8), lambda1 = 1, lambda2 = 0.5 (best value on 2 of 3 datasets,
   "lambda2 <= 0.5", Sec. 4.6, p.10).
 * AL (MIUAL, Sec. 3.4): Inc(u) = sum_a sum_b KL(F(A_s(u^a)) || F(A_s(u^b))) (Eq. 3.9); Ent(u) = entropy of
   F(A_w(u)) (Eq. 3.10); Acq = Ent x Inc (Eq. 3.11); the top-K samples are labeled; Algorithm 1 alternates E SSL
   iterations and one query; 5 cycles, initial labeled set class-balanced ("uniformly sampling from each class"),
   warm-started model (p.6).
 * Optimiser (p.6): SGD momentum 0.9, wd 3e-4, lr 0.03, cosine decay; EMA of the weights with momentum 0.999.
 * Strong perturbation = FlexMatch's (TorchSSL) RandAugment (p.6); weak = flips (p.4, p.10).

Interpretations where the paper is under-specified:
 * FlexMatch threshold warm-up (denominator max(max_c sigma, #unused)), as in the TorchSSL FlexMatch the paper builds
   on; without it Eq. (3.4) is 0/0 at the start. Linear mapping T = beta * tau exactly as Eq. (3.5).
 * One strong view per image, resized to the 3 resolutions ("the strongly perturbed images are resized", p.5);
   antialiased bilinear down-sampling, fed directly to the fully-convolutional network + GAP.
 * Eq. (3.7) norm read as squared L2 on softmax outputs (the PDF glyph is ambiguous between ||.||_2 and ||.||^2).
 * Strong aug = TorchSSL RandAugment: 3 random ops with random magnitude + Cutout (random size <= 0.5 side, grey),
   then flip + reflect-pad crop; weak = TorchSSL weak (flip + reflect-pad crop) + vertical flip (paper's example).
 * The EMA model is evaluated (TorchSSL convention) and used for AL scoring; scoring uses one random weak and one
   random strong view per candidate (Eq. 3.9/3.10 are defined on perturbed views). Nesterov momentum, cos(7 pi t/16T)
   schedule and no weight decay on BN/bias follow TorchSSL.

Active learning inside one harness run (al=1, default; required by our protocol): the initial labeled set is a
class-balanced random half (al_init = 0.5 ~ 10% of the training pool, as the paper's 10% initial set) of our FIXED
20% labeled split S['labeled']; 5 cycles (al_rounds = 4 queries at iters 600/1200/1800/2400 of 3,000) each query the
top-K not-yet-revealed images of S['labeled'] by Acq (training images only; never val/test/external); K = an equal
share of the remainder, the last query reveals the rest, so the final labeled set equals the fixed split and no
label outside it is ever used. Unrevealed split images stay in the unlabeled stream. Queries are logged to
<run>/al_log.json. Because queries are restricted to the fixed split, AL only decides the ORDER in which the fixed
labels are revealed (paper: queries from the whole unlabeled pool, 5% of it per cycle).
al=0: the strict like-for-like variant (full fixed split from iteration 0, no queries; MCSSL only).

Remaining deviations (shared protocol): frozen ImageNet ResNet-101 + trainable 1x1 reduction + linear head (paper:
ResNet-50, fully trained); 256-px ultrasound frames resampled in-image instead of histopathology patches; 3,000
iterations in total (paper 100 epochs), labeled batch 16 (= paper) / unlabeled 32 (paper 48, ratio 3);
EMA warm-up m <- min(0.999, 1 - 1/(t+1)) for the compressed schedule; checkpoint selection on validation by the
harness (the validation set never enters the AL score)."""
import copy, json, math, os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import ImageDraw
from torch.utils.data import Dataset, DataLoader
from caustd import data as D
from .base import Method, Encoder, register


# ----------------------------------------------------------------------------------------------- augmentation
class RandMagRandAugment(T.RandAugment):
    """TorchSSL-style RandAugment: n random ops, each with a random magnitude."""
    def forward(self, img):
        self.magnitude = random.randint(0, self.num_magnitude_bins - 1)
        return super().forward(img)


class PILCutout:
    """TorchSSL Cutout: one square of side v * W, v ~ U(0, max_v), filled with grey."""
    def __init__(self, max_v=0.5, fill=127):
        self.max_v, self.fill = max_v, fill

    def __call__(self, img):
        W, H = img.size
        s = random.random() * self.max_v * W
        x0, y0 = random.uniform(0, W), random.uniform(0, H)
        x0, y0 = int(max(0, x0 - s / 2)), int(max(0, y0 - s / 2))
        img = img.copy()
        ImageDraw.Draw(img).rectangle([x0, y0, min(W, x0 + s), min(H, y0 + s)], fill=self.fill)
        return img


def make_tf(out=256):
    pad = int(out * 0.125)
    weak = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomCrop(out, padding=pad, padding_mode='reflect')])
    strong = T.Compose([RandMagRandAugment(num_ops=3), PILCutout(0.5),
                        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                        T.RandomCrop(out, padding=pad, padding_mode='reflect')])
    return weak, strong


# ----------------------------------------------------------------------------------------------- data
class DynamicSet(Dataset):
    """Samples uniformly (with replacement) from the ACTIVE rows of `base`; the active set is a shared-memory
    tensor, so updates made in the main process are seen by persistent DataLoader workers. __len__ is fixed."""
    def __init__(self, base, active, length):
        self.base, self.n = base, length
        self.idx = torch.zeros(len(active), dtype=torch.long).share_memory_()
        self.k = torch.zeros(1, dtype=torch.long).share_memory_()
        self.set_active(active)

    def set_active(self, active):
        a = torch.as_tensor(np.flatnonzero(active), dtype=torch.long)
        self.idx[:len(a)] = a
        self.k[0] = len(a)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        j = int(self.idx[int(torch.randint(int(self.k[0]), (1,)))])
        return self.base[j]


class WeakStrongIdx(D.UnlabeledSet):
    """(weak, strong, index): the index feeds FlexMatch's per-sample learning status."""
    def __getitem__(self, i):
        _, p = self.items[i]
        img = self.cache.get(p).resize((self.out, self.out), D.Image.BICUBIC)
        return D.to_tensor3(self.weak(img), self.out), D.to_tensor3(self.strong(img), self.out), i


def resize(x, s):
    return x if x.shape[-1] == s else F.interpolate(x, size=(s, s), mode='bilinear', antialias=True,
                                                    align_corners=False)


class _EvalView(nn.Module):
    """Frozen body + EMA reduction + EMA head (not registered in the method: no duplicated state)."""
    def __init__(self, enc, reduce, head):
        super().__init__()
        self.enc, self.reduce, self.head = enc, reduce, head

    def features(self, x):
        with torch.no_grad():
            f = self.enc.bb.body(x)
        return self.reduce(f).mean((2, 3))

    def logits(self, x):
        return self.head(self.features(x))


@register('mcssal')
class MCSSAL(Method):
    needs_unlabeled = True

    def build(self):
        o = self.opt
        self.res = [int(r) for r in str(self.opts.get('res', '256,192,128')).split(',')]
        self.n_unl_views = 2
        self.tau, self.lam1, self.lam2 = o('tau', 0.95), o('lambda1', 1.0), o('lambda2', 0.5)
        self.m0 = o('ema', 0.999)
        self.al = bool(o('al', 1, int))
        self.al_init, self.al_rounds = o('al_init', 0.5), o('al_rounds', 4, int)
        self.enc = Encoder(512, pretrained=not self.a.no_pretrained)
        self.head = nn.Linear(512, 2)
        self.ema_reduce, self.ema_head = copy.deepcopy(self.enc.bb.reduce), copy.deepcopy(self.head)
        for p in list(self.ema_reduce.parameters()) + list(self.ema_head.parameters()):
            p.requires_grad_(False)
        object.__setattr__(self, '_eview', _EvalView(self.enc, self.ema_reduce, self.ema_head))
        self.tf_weak, self.tf_strong = make_tf()
        T_ = self.a.iters
        self.lr_lambda = lambda it: math.cos(7 * math.pi * min(it, T_) / (16 * T_))
        S = self.ctx['S']
        self.lab = S['labeled'].reset_index(drop=True)
        self.lab_frame = S['labeled']                           # final labeled budget = the fixed split
        n = len(self.lab)
        if self.al:
            self.revealed = self._balanced_init(seed=3000 + self.a.seed + 17 * max(self.a.fold, 0))
            self.query_at = [round(T_ * (r + 1) / (self.al_rounds + 1)) for r in range(self.al_rounds)]
        else:
            self.revealed = np.ones(n, dtype=bool)
            self.query_at = []
        self.n_unl0 = len(S['unlabeled'])
        n_pool = self.n_unl0 + (n if self.al else 0)
        sel = torch.full((n_pool,), -1, dtype=torch.long)       # FlexMatch learning status (-2 = not in pool)
        if self.al:
            sel[self.n_unl0:][torch.as_tensor(self.revealed)] = -2
        self.register_buffer('sel_label', sel)
        self.al_log = [dict(it=0, n_labeled=int(self.revealed.sum()),
                            n_pos=int(self.lab.label.values[self.revealed].sum()))]
        self._lab_ds = self._unl_ds = None

    def _balanced_init(self, seed):
        """Class-balanced random initial labeled set inside the fixed split (paper p.6)."""
        rng = np.random.RandomState(seed)
        y = self.lab.label.values.astype(int)
        n0 = int(round(self.al_init * len(y)))
        idx = {c: rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)}
        k0 = min(len(idx[0]), n0 // 2)
        k1 = min(len(idx[1]), n0 - k0)                          # fill from the other class if one is too small
        k = {0: min(len(idx[0]), n0 - k1), 1: k1}
        r = np.zeros(len(y), dtype=bool)
        for c in (0, 1):
            r[idx[c][:k[c]]] = True
        return r

    # ---- data / optimisation hooks
    def labeled_dataset(self):
        base = D.LabeledSet(self.lab, self.ctx['cache'], self.tf_weak)
        self._lab_ds = DynamicSet(base, self.revealed, len(self.lab))
        return self._lab_ds

    def unlabeled_dataset(self):
        S, c = self.ctx['S'], self.ctx['cache']
        if not self.al:
            return WeakStrongIdx(S['unlabeled'], c, self.tf_weak, self.tf_strong)
        frame = D.pd.concat([S['unlabeled'], self.lab])         # unrevealed labeled-split images are unlabeled
        base = WeakStrongIdx(frame, c, self.tf_weak, self.tf_strong)
        self._unl_ds = DynamicSet(base, self._unl_active(), len(frame))
        return self._unl_ds

    def _unl_active(self):
        return np.concatenate([np.ones(self.n_unl0, dtype=bool), ~self.revealed])

    def make_optimizer(self, params):
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        return torch.optim.SGD([dict(params=decay, weight_decay=self.opt('wd', 3e-4)),
                                dict(params=no_decay, weight_decay=0.0)],
                               lr=self.opt('lr', 0.03), momentum=0.9, nesterov=True)

    # ---- model
    def logits(self, x):
        return self.head(self.enc(x))

    def features(self, x):
        return self.enc(x)

    def eval_model(self):
        return self._eview

    def train(self, mode=True):
        super().train(mode)
        self.ema_reduce.eval()
        return self

    # ---- training
    def _thresholds(self):
        """FlexMatch CPL, Eq. (3.3)-(3.5) with the TorchSSL threshold warm-up."""
        s = self.sel_label
        sigma = torch.stack([(s == c).sum() for c in (0, 1)]).float()
        unused = (s == -1).sum().float()
        beta = sigma / torch.maximum(sigma.max(), unused).clamp_min(1)
        return beta * self.tau

    def train_step(self, it, xl, yl, unl):
        uw, us, idx = unl
        B, U = len(xl), len(uw)
        lg0 = self.logits(torch.cat([xl, uw, us])).float()      # full resolution (r = 1)
        l_s = F.cross_entropy(lg0[:B], yl)                      # Eq. 3.1
        with torch.no_grad():
            conf, yhat = torch.softmax(lg0[B:B + U].detach(), 1).max(1)
            hit = conf >= self.tau                              # Eq. 3.3 learning status
            if hit.any():
                self.sel_label[idx[hit]] = yhat[hit]
            thr = self._thresholds()
            mask = (conf >= thr[yhat]).float()
        ps, l_u = [], 0.
        for r, s in enumerate(self.res):
            lg = lg0[B + U:] if s == us.shape[-1] else self.logits(resize(us, s)).float()
            l_u = l_u + (F.cross_entropy(lg, yhat, reduction='none') * mask).mean() / len(self.res)   # Eq. 3.6
            ps.append(torch.softmax(lg, 1))
        n = len(ps)
        l_ms = sum(((ps[a] - ps[b]) ** 2).sum(1).mean() for a in range(n) for b in range(n) if a != b) / n  # Eq. 3.7
        loss = l_s + self.lam1 * l_u + self.lam2 * l_ms          # Eq. 3.8
        return loss, {'s': l_s.item(), 'u': float(torch.as_tensor(l_u).detach()), 'ms': float(l_ms.detach()), 'mask': mask.mean().item(),
                      'thr0': float(thr[0]), 'thr1': float(thr[1]), 'n_lab': int(self.revealed.sum())}

    # ---- active learning (MIUAL)
    @torch.no_grad()
    def _score(self, frame):
        """Acq(u) = Ent(F(A_w(u))) x sum_a sum_b KL(F(A_s(u^a)) || F(A_s(u^b))) (Eq. 3.9-3.11), EMA model."""
        m = self.eval_model()
        was = self.training
        self.eval()
        ds = WeakStrongIdx(frame, self.ctx['cache'], self.tf_weak, self.tf_strong)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=self.a.workers)
        out = []
        for xw, xs, _ in dl:
            xw, xs = xw.to(self.dev, non_blocking=True), xs.to(self.dev, non_blocking=True)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
                pw = torch.softmax(m.logits(xw).float(), 1)
                p = [torch.softmax(m.logits(resize(xs, s)).float(), 1).clamp_min(1e-8) for s in self.res]
            ent = -(pw * pw.clamp_min(1e-8).log()).sum(1)
            inc = sum((p[a] * (p[a].log() - p[b].log())).sum(1) for a in range(len(p)) for b in range(len(p)))
            out.append(ent * inc)
        self.train(was)
        return torch.cat(out).cpu().numpy()

    def after_step(self, it):
        with torch.no_grad():                                   # EMA (momentum 0.999, p.6)
            m = min(self.m0, 1 - 1 / (it + 1))
            for t, s in ((self.ema_reduce, self.enc.bb.reduce), (self.ema_head, self.head)):
                for pt, ps in zip(t.parameters(), s.parameters()):
                    pt.mul_(m).add_(ps.detach(), alpha=1 - m)
                for bt, bs in zip(t.buffers(), s.buffers()):
                    bt.copy_(bs)
        if it + 1 not in self.query_at:
            return
        r = self.query_at.index(it + 1)
        cand = np.flatnonzero(~self.revealed)
        if len(cand) == 0:
            return
        last = r == len(self.query_at) - 1
        K = len(cand) if last else int(round(len(cand) / (len(self.query_at) - r)))
        s = self._score(self.lab.iloc[cand])
        order = np.argsort(-s)
        q = cand[order[:K]]                                     # top-K by Acq
        self.revealed[q] = True
        self.sel_label[self.n_unl0 + torch.as_tensor(q, device=self.sel_label.device)] = -2   # leaves the unlabeled pool
        self._lab_ds.set_active(self.revealed)
        if self._unl_ds is not None:
            self._unl_ds.set_active(self._unl_active())
        self.al_log.append(dict(it=it + 1, queried=int(len(q)), n_labeled=int(self.revealed.sum()),
                                n_pos=int(self.lab.label.values[self.revealed].sum()),
                                mean_acq_queried=float(s[order[:K]].mean()), mean_acq_pool=float(s.mean())))
        print(f'[AL] it {it+1}: queried {len(q)} images -> labeled {int(self.revealed.sum())}/{len(self.lab)}',
              flush=True)
        with open(os.path.join(self.ctx['rdir'], 'al_log.json'), 'w') as f:
            json.dump(self.al_log, f, indent=1)
