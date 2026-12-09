"""PromptMatch (Xu, Yang, Li, Li, Guo, Wang, "PromptMatch: Semi-supervised visual prompt tuning for medical image
classification", Medical Image Analysis 115:104274, online 4 Sep 2026), re-implemented from the official code
(github.com/fdu-farm/PromptMatch: tune_medical.py, src/engine/PromptMatchTrainer.py, src/models/vit_prompt/
swin_transformer.py, src/models/vit_models.py, src/solver/optimizer.py, configs/prompt/isic/..., sh/isic/isic.sh) per
the original paper, and verified against the full paper on 2026-11-21
(the original paper). Paper/code disagreements: the released ISIC launcher reproduces the
paper's ISIC hyper-parameters exactly, so the code is followed where the paper text is looser (VAT radius, lambda_2
ramp, SupCon form); see the verification file.

Faithful parts (CODE): frozen ImageNet-22k Swin-B (patch 4, window 7, depths 2/2/18/2, dims 128-1024; timm
'swin_base_patch4_window7_224.ms_in22k', always in eval mode); deep VPT prompts, 5 tokens, prepended (shallow prompt
after patch embedding for the first block, one deep set per remaining block: 1/2/18/2), U(-v, v) init with
v = sqrt(6/(3*4*4+128)), prompt dropout 0.1; prompts expanded to every window, zero relative-position bias and zero
shift mask for prompt rows/columns, prompt outputs averaged over windows; Instance-Specific Prompts before every
block, P~ = alpha*AdaptiveAvgPool1d_5(patch tokens) + (1-alpha)*P with alpha = 0.02 (released ISIC script);
main head = final LayerNorm, mean over all tokens, Linear(1024, 2); 24 Deep-Prompt-Supervision heads on the
window-averaged prompt outputs of every block (last block: final-normed prompt average), w_dps = 0.01;
prompt-space VAT on the last-stage deep prompts (row-wise normalised Gaussian init, xi = 0.01, 8 power iterations,
radius 1 per token row, KL(p^ || q) with 'batchmean', p^ detached in the power iterations but NOT in the final KL
as in the code), weight 1; SupCon (tau = base tau = 0.07, contrast_mode 'all') on L2-normalised final prompt
averages of the labeled batch (labels) + confident unlabeled samples (conf > 0.95, pseudo-labels), weight
0.05 * sigmoid ramp-up; supervised-only first 20 % of training; SGD lr 0.008 (= 0.128/256 x 16), momentum 0.9,
wd 0.01 (none on the main-head bias), linear warm-up 10 % then cosine (paper p. 6 and tune_medical.py; FIXED
2026-11-21 from lr 1e-3 / wd 1e-4, which were the yaml values that tune_medical.py overwrites); bf16 autocast,
grad-norm clip 5; inference with the main head only.

Declared deviations (shared protocol): Swin-B backbone instead of the shared ResNet-101 (VPT prompts need a
transformer; allowed deviation); 256-px grayscale inputs (x3 channels, ImageNet normalisation) bilinearly resized to
224 inside the model; our standard weak augmentation (flip + reflect-pad random crop, full field of view) instead of
the paper's resize-256 / RandomCrop-224 / HFlip (both are flip + random-translation crops; ours keeps the
evaluation input identical to all other baselines);
labeled batch 16 / unlabeled batch 32 (official 16/48); 3,000 iterations with epoch switches mapped to fractions
(supervised-only until 600 it, LR warm-up 300 it, SupCon ramp 600 -> 3,000); 2 classes; validation-based selection
by the harness.

INFERRED / implementation choices: the unlabeled branch uses the weak view only (official uses one augmented view);
prompt dropout is applied to P before the ISP mixing; the patch-merged prompt tokens of the official code are
discarded by the next block's deep prompt, so they are not computed; for efficiency the VAT passes re-run only
stage 4 on the cached stage-3 output (identical forward function because only stage-4 prompts are perturbed;
gradients of the final adversarial KL still flow through the cached graph into earlier prompts; the only
difference is that earlier-stage prompt-dropout masks are shared instead of re-sampled); SupCon anchors without a
positive are skipped (avoids the 0/0 of the reference SupCon with single views)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from caustd import data as D
from .base import Method, register


def _t2(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def window_partition(x, ws):                   # B H W C -> (B*nW) x ws0*ws1 x C
    B, H, W, C = x.shape
    x = x.view(B, H // ws[0], ws[0], W // ws[1], ws[1], C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws[0] * ws[1], C)


def window_reverse(w, ws, B, H, W):
    C = w.shape[-1]
    x = w.view(B, H // ws[0], W // ws[1], ws[0], ws[1], C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)


def shift_mask(H, W, ws, ss, device):          # standard Swin shifted-window mask, nW x L x L (0 / -100)
    img = torch.zeros(1, H, W, 1, device=device)
    cnt = 0
    for h in (slice(0, -ws[0]), slice(-ws[0], -ss[0]), slice(-ss[0], None)):
        for w in (slice(0, -ws[1]), slice(-ws[1], -ss[1]), slice(-ss[1], None)):
            img[:, h, w, :] = cnt; cnt += 1
    mw = window_partition(img, ws).squeeze(-1)
    m = mw[:, None, :] - mw[:, :, None]
    return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)


def supcon(feat, labels, tau=0.07, base_tau=0.07):
    """SupConLoss (Khosla et al.) with one view per sample, contrast_mode='all'."""
    N = feat.shape[0]
    logits = feat @ feat.t() / tau
    logits = logits - logits.max(1, keepdim=True)[0].detach()
    eye = torch.eye(N, dtype=torch.bool, device=feat.device)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    exp = torch.exp(logits).masked_fill(eye, 0)
    log_prob = logits - torch.log(exp.sum(1, keepdim=True))
    npos = pos.sum(1)
    keep = npos > 0
    if not keep.any():
        return feat.sum() * 0
    mlpp = (log_prob * pos).sum(1)[keep] / npos[keep]
    return -(tau / base_tau) * mlpp.mean()


@register('promptmatch')
class PromptMatch(Method):
    needs_unlabeled = True

    def build(self):
        import timm
        self.sw = timm.create_model(self.opts.get('backbone', 'swin_base_patch4_window7_224.ms_in22k'),
                                    pretrained=not self.a.no_pretrained, num_classes=0)
        for p in self.sw.parameters():
            p.requires_grad_(False)
        self.Np = int(self.opt('num_tokens', 5))
        self.alpha = self.opt('dynamic_weight', 0.02)
        self.w_dps = self.opt('w_dps', 0.01)
        self.w_con = self.opt('w_con', 0.05)
        self.w_adv = self.opt('w_adv', 1.0)
        self.xi, self.n_power, self.eps = self.opt('xi', 0.01), int(self.opt('n_power', 8)), self.opt('eps', 1.0)
        self.thr = self.opt('thr', 0.95)
        n = self.a.iters
        self.t_ssl = int(self.opt('ssl_frac', 0.2) * n)
        dims = [st.blocks[0].norm1.normalized_shape[0] for st in self.sw.layers]
        depths = [len(st.blocks) for st in self.sw.layers]
        self.dims, self.depths = dims, depths
        v = math.sqrt(6.0 / float(3 * 4 * 4 + dims[0]))
        self.shallow = nn.Parameter(torch.empty(1, self.Np, dims[0]).uniform_(-v, v))
        self.deep = nn.ParameterList([nn.Parameter(torch.empty(dep - (1 if s == 0 else 0), self.Np, dims[s]).uniform_(-v, v))
                                      for s, dep in enumerate(depths)])
        self.pdrop = nn.Dropout(0.1)
        self.head = nn.Linear(dims[-1], 2)
        self.dps = nn.ModuleList([nn.Linear(dims[s], 2) for s, dep in enumerate(depths) for _ in range(dep)])
        self._masks = {}
        warm = max(1, int(self.opt('warm_frac', 0.1) * n))
        self.lr_lambda = lambda it: (it + 1) / warm if it < warm else \
            0.5 * (1 + math.cos(math.pi * min(it - warm, n - warm) / max(1, n - warm)))

    def train(self, mode=True):
        super().train(mode)
        self.sw.eval()                                          # frozen backbone: no dropout / drop-path
        return self

    def unlabeled_dataset(self):                                # weak view only (strong view unused)
        S, w = self.ctx['S'], self.ctx['weak']
        return D.UnlabeledSet(S['unlabeled'], self.ctx['cache'], w, w)

    def make_optimizer(self, params):
        # Paper Sec. 4.2.1 (p. 6): ISIC2018 lr 0.008, SGD momentum 0.9, weight decay 0.01. Official tune_medical.py:
        # lr = 0.128 / 256 * batch 16 = 0.008, wd = 0.01 (the yaml BASE_LR/WEIGHT_DECAY are overwritten there).
        # VPT optimizer: no weight decay on the main head bias ("last_layer.bias").
        ids = {id(p) for p in params}
        nd = [p for n, p in self.named_parameters() if id(p) in ids and n == 'head.bias']
        dec = [p for p in params if all(p is not q for q in nd)]
        return torch.optim.SGD([{'params': dec}, {'params': nd, 'weight_decay': 0.0}], lr=self.opt('lr', 0.008),
                               momentum=0.9, weight_decay=self.opt('wd', 0.01))

    # ------------------------------------------------------------------ prompted Swin
    def _mask(self, H, W, ws, ss, dev):
        if not any(ss):
            return None
        k = (H, W, ws, ss)
        if k not in self._masks:
            self._masks[k] = shift_mask(H, W, ws, ss, dev)
        return self._masks[k]

    def _block(self, blk, x, prompt):
        """x: B H W C (NHWC), prompt: B Np C -> (x', prompt')."""
        B, H, W, C = x.shape
        Np = prompt.shape[1]
        tok = torch.cat([prompt.to(x.dtype), x.reshape(B, H * W, C)], 1)
        t = blk.norm1(tok)
        p, xs = t[:, :Np], t[:, Np:].reshape(B, H, W, C)
        ws, ss = _t2(blk.window_size), _t2(blk.shift_size)
        if any(ss):
            xs = torch.roll(xs, shifts=(-ss[0], -ss[1]), dims=(1, 2))
        win = window_partition(xs, ws)
        nW = win.shape[0] // B
        a_in = torch.cat([p[:, None].expand(B, nW, Np, C).reshape(B * nW, Np, C), win], 1)
        at = blk.attn
        L = ws[0] * ws[1]; N = Np + L; nH = at.num_heads
        qkv = at.qkv(a_in).reshape(B * nW, N, 3, nH, C // nH).permute(2, 0, 3, 1, 4)
        rel = at.relative_position_bias_table[at.relative_position_index.view(-1)].view(L, L, -1).permute(2, 0, 1)
        bias = torch.zeros(nH, N, N, device=x.device, dtype=torch.float32)
        bias[:, Np:, Np:] = rel.float()
        m = self._mask(H, W, ws, ss, x.device)
        if m is not None:
            mm = torch.zeros(nW, N, N, device=x.device)
            mm[:, Np:, Np:] = m
            bias = (bias[None] + mm[:, None])[None].expand(B, -1, -1, -1, -1).reshape(B * nW, nH, N, N)
        else:
            bias = bias[None]
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias.to(qkv.dtype))
        o = at.proj(o.transpose(1, 2).reshape(B * nW, N, C))
        po = o[:, :Np].reshape(B, nW, Np, C).mean(1)
        xo = window_reverse(o[:, Np:], ws, B, H, W)
        if any(ss):
            xo = torch.roll(xo, shifts=(ss[0], ss[1]), dims=(1, 2))
        tok = tok + torch.cat([po, xo.reshape(B, H * W, C)], 1)
        tok = tok + blk.mlp(blk.norm2(tok))
        return tok[:, Np:].reshape(B, H, W, C), tok[:, :Np]

    def _prompt(self, s, i, x):
        if s == 0 and i == 0:
            P = self.shallow
        else:
            P = self.deep[s][i - 1 if s == 0 else i][None]
        P = self.pdrop(P).expand(x.shape[0], -1, -1)
        if self.alpha > 0:                                      # Instance-Specific Prompts
            B, H, W, C = x.shape
            pooled = F.adaptive_avg_pool1d(x.reshape(B, H * W, C).transpose(1, 2), self.Np).transpose(1, 2)
            P = self.alpha * pooled + (1 - self.alpha) * P.to(pooled.dtype)
        return P

    def _stage(self, s, x, deep_override=None, dps_out=None):
        st = self.sw.layers[s]
        x = st.downsample(x)
        p = None
        for i, blk in enumerate(st.blocks):
            if deep_override is not None:
                P = self.pdrop(deep_override[i][None]).expand(x.shape[0], -1, -1)
                B, H, W, C = x.shape
                pooled = F.adaptive_avg_pool1d(x.reshape(B, H * W, C).transpose(1, 2), self.Np).transpose(1, 2)
                P = self.alpha * pooled + (1 - self.alpha) * P.to(pooled.dtype)
            else:
                P = self._prompt(s, i, x)
            x, p = self._block(blk, x, P)
            if dps_out is not None:
                dps_out.append(p.mean(1))
        return x, p

    def trunk(self, x, dps_out=None):
        """Stages 1-3 -> NHWC tokens entering stage 4."""
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=224, mode='bilinear', align_corners=False, antialias=True)
        x = self.sw.patch_embed(x)
        if x.dim() == 3:                                        # older timm: B L C
            h = int(math.isqrt(x.shape[1])); x = x.reshape(x.shape[0], h, h, -1)
        for s in range(len(self.sw.layers) - 1):
            x, _ = self._stage(s, x, dps_out=dps_out)
        return x

    def top(self, x, deep_override=None, dps_out=None):
        """Last stage + final norm + heads -> (logits, normalised-prompt average)."""
        x, p = self._stage(len(self.sw.layers) - 1, x, deep_override, dps_out)
        B, H, W, C = x.shape
        tok = self.sw.norm(torch.cat([p, x.reshape(B, H * W, C)], 1))
        pf = tok[:, :self.Np].mean(1)
        if dps_out is not None:
            dps_out[-1] = pf                                    # last block: final-normed prompt average
        return self.head(tok.mean(1)), pf, tok.mean(1)

    def logits(self, x):
        return self.top(self.trunk(x))[0]

    def features(self, x):
        return self.top(self.trunk(x))[2]

    # ------------------------------------------------------------------ training
    def train_step(self, it, xl, yl, unl):
        dps = []
        lg, pf_l, _ = self.top(self.trunk(xl, dps), dps_out=dps)
        l_ce = F.cross_entropy(lg.float(), yl)
        l_dps = sum(F.cross_entropy(h(f).float(), yl) for h, f in zip(self.dps, dps))
        loss = l_ce + self.w_dps * l_dps
        logs = {'ce': l_ce.item(), 'dps': l_dps.item()}
        if it < self.t_ssl or unl is None:
            return loss, logs
        xu = unl[0]
        tu = self.trunk(xu)
        lu, pf_u, _ = self.top(tu)
        p_hat = torch.softmax(lu.float(), 1)
        # --- prompt-space VAT on the last-stage deep prompts
        P3 = self.deep[-1]
        tu_d, ph_d = tu.detach(), p_hat.detach()
        d = F.normalize(torch.randn_like(P3, dtype=torch.float32), dim=-1)
        for _ in range(self.n_power):
            d.requires_grad_(True)
            with torch.enable_grad():
                lq = self.top(tu_d, deep_override=P3.detach() + self.xi * d)[0]
                dist = F.kl_div(F.log_softmax(lq.float(), 1), ph_d, reduction='batchmean')
                g = torch.autograd.grad(dist, d)[0]
            d = F.normalize(g.detach().float(), dim=-1)
        l_adv_logits = self.top(tu, deep_override=P3 + self.eps * d)[0]
        l_adv = F.kl_div(F.log_softmax(l_adv_logits.float(), 1), p_hat, reduction='batchmean')
        # --- SupCon on prompt features (labeled + confident unlabeled)
        conf, yhat = p_hat.detach().max(1)
        keep = conf > self.thr
        feats = F.normalize(torch.cat([pf_l, pf_u[keep]]).float(), dim=1)
        labs = torch.cat([yl, yhat[keep]])
        l_con = supcon(feats, labs)
        r = min(1.0, max(0.0, (it - self.t_ssl) / max(1, self.a.iters - self.t_ssl)))
        lam = self.w_con * math.exp(-5 * (1 - r) ** 2)
        loss = loss + self.w_adv * l_adv + lam * l_con
        logs.update(adv=l_adv.item(), con=l_con.item(), n_conf=int(keep.sum()))
        return loss, logs
