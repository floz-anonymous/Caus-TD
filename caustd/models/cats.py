"""CaTS network (Sec. III-D of the paper) and the plain head used by baselines.

Backbone: ImageNet ResNet-101 (frozen) -> channel attention (CHAtt) + position attention (POSAtt)
-> 1x1 projection to d_e  =>  S in R^{hw x d_e}.
Causal branch: n_Q learnable queries refined by an n_L-layer transformer decoder with cross-attention on
positionally encoded S (Eq. 12)  =>  F_cau = mean over queries.
Confounding branch (single residual confounder, Eq. 13): complementary attention of the last decoder layer,
   F_con = mean_q  normalize(1 - A_q) S ,   A = softmax(Q~ S~^T / sqrt(d_e)).
Heads: eta = MLP(F) (hidden), mu = Psi(eta) (logits).  Backdoor intervention perturbs eta_cau with
confounder embeddings eta_con drawn class-agnostically from a memory bank.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ------------------------------------------------------------------ backbone + DANet attention
class ChannelAttention(nn.Module):   # DANet CAM
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = x.view(b, c, -1)
        e = torch.bmm(q, q.transpose(1, 2))
        e = e.max(-1, keepdim=True)[0].expand_as(e) - e
        a = torch.softmax(e, -1)
        return self.gamma * torch.bmm(a, q).view(b, c, h, w) + x


class PositionAttention(nn.Module):  # DANet PAM
    def __init__(self, c):
        super().__init__()
        self.q, self.k, self.v = nn.Conv2d(c, c // 8, 1), nn.Conv2d(c, c // 8, 1), nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).view(b, -1, h * w).transpose(1, 2)
        k = self.k(x).view(b, -1, h * w)
        a = torch.softmax(torch.bmm(q, k), -1)
        v = self.v(x).view(b, c, h * w)
        return self.gamma * torch.bmm(v, a.transpose(1, 2)).view(b, c, h, w) + x


class Backbone(nn.Module):
    def __init__(self, d_e=512, pretrained=True, freeze=True):
        super().__init__()
        w = torchvision.models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet101(weights=w)
        self.body = nn.Sequential(*list(r.children())[:-2])          # B x 2048 x h x w
        self.freeze = freeze
        if freeze:
            for p in self.body.parameters():
                p.requires_grad_(False)
        self.reduce = nn.Sequential(nn.Conv2d(2048, d_e, 1, bias=False), nn.BatchNorm2d(d_e), nn.ReLU(True))
        self.cha, self.pos = ChannelAttention(), PositionAttention(d_e)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.body.eval()                                        # keep frozen BN statistics
        return self

    def forward(self, x):
        if self.freeze:
            with torch.no_grad():
                f = self.body(x)
        else:
            f = self.body(x)
        f = self.reduce(f)
        return self.cha(f) + self.pos(f)                            # DANet sum fusion


def sine_pos_2d(h, w, d, device):
    """Fixed 2D sinusoidal positional encoding, (h*w) x d."""
    assert d % 4 == 0
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    omega = 1.0 / (10000 ** (torch.arange(d // 4, device=device) / (d // 4)))
    out = [torch.sin(x.flatten()[:, None] * omega), torch.cos(x.flatten()[:, None] * omega),
           torch.sin(y.flatten()[:, None] * omega), torch.cos(y.flatten()[:, None] * omega)]
    return torch.cat(out, 1).float()


# ------------------------------------------------------------------ causal decoder
class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, drop=0.1):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)   # no attention dropout: A feeds Eq. 13
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, q, qpos, mem_k, mem_v):
        h = self.n1(q)
        q = q + self.drop(self.sa(h + qpos, h + qpos, h, need_weights=False)[0])
        h = self.n2(q)
        out, attn = self.ca(h + qpos, mem_k, mem_v, need_weights=True, average_attn_weights=True)
        q = q + self.drop(out)
        q = q + self.drop(self.ff(self.n3(q)))
        return q, attn                                              # attn: B x nQ x hw


class MLPHead(nn.Module):
    """eta = MLP(F) ; mu = Psi(eta)."""

    def __init__(self, d, hidden, n_cls, drop=0.3):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(True), nn.Dropout(drop))
        self.psi = nn.Linear(hidden, n_cls)

    def forward(self, f):
        eta = self.mlp(f)
        return eta, self.psi(eta)


class CaTSNet(nn.Module):
    def __init__(self, n_cls=2, d_e=512, n_layers=6, n_queries=8, heads=8, ff=2048, hidden=512,
                 pretrained=True, causal=True):
        super().__init__()
        self.backbone = Backbone(d_e, pretrained)
        self.causal = causal
        self.d_e = d_e
        if causal:
            self.query_pos = nn.Parameter(torch.randn(n_queries, d_e) * 0.02)
            self.layers = nn.ModuleList(DecoderLayer(d_e, heads, ff) for _ in range(n_layers))
            self.norm = nn.LayerNorm(d_e)
            self.head_con = MLPHead(d_e, hidden, n_cls)
        self.head_cau = MLPHead(d_e, hidden, n_cls)

    def forward(self, x):
        s = self.backbone(x)                                        # B x d x h x w
        b, d, h, w = s.shape
        S = s.flatten(2).transpose(1, 2)                            # B x hw x d
        if not self.causal:                                         # plain head (baselines / ablation)
            f = S.mean(1)
            eta, mu = self.head_cau(f)
            return dict(eta_cau=eta, mu_cau=mu, f_cau=f)
        pos = sine_pos_2d(h, w, d, x.device)[None]
        S_pos = S + pos                                             # S~ (positionally encoded)
        q = torch.zeros(b, self.query_pos.shape[0], d, device=x.device, dtype=S.dtype)  # Q_init = 0
        qpos = self.query_pos[None].expand(b, -1, -1)
        attn = None
        for layer in self.layers:
            q, attn = layer(q, qpos, S_pos, S)
        q = self.norm(q)
        f_cau = q.mean(1)                                           # F_cau
        comp = (1.0 - attn).clamp_min(0)                            # complementary attention (Eq. 13)
        comp = comp / comp.sum(-1, keepdim=True).clamp_min(1e-6)
        f_con = torch.bmm(comp, S).mean(1)                          # F_con
        eta_cau, mu_cau = self.head_cau(f_cau)
        eta_con, mu_con = self.head_con(f_con)
        return dict(eta_cau=eta_cau, mu_cau=mu_cau, eta_con=eta_con, mu_con=mu_con,
                    f_cau=f_cau, f_con=f_con, attn=attn)

    def intervene(self, eta_cau, eta_con_sampled):
        """Backdoor-style intervention: mu^ = Psi(eta_cau + eta_con')  (Eq. 16)."""
        return self.head_cau.psi(eta_cau + eta_con_sampled)


class ConfounderBank:
    """FIFO memory of confounder embeddings from labeled images. Sampling is CLASS-AGNOSTIC
    (marginal P(z)), as backdoor adjustment requires; 'stratified' reproduces the old label-conditioned
    sampling for the ablation."""

    def __init__(self, size, dim, device):
        self.size, self.ptr, self.full = size, 0, False
        self.emb = torch.zeros(size, dim, device=device)
        self.lab = torch.zeros(size, dtype=torch.long, device=device)

    @torch.no_grad()
    def push(self, emb, lab):
        n = emb.shape[0]
        idx = (torch.arange(n, device=emb.device) + self.ptr) % self.size
        self.emb[idx], self.lab[idx] = emb.detach().float(), lab
        self.ptr = (self.ptr + n) % self.size
        self.full = self.full or self.ptr < n

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, labels, mode='marginal'):
        n = len(self)
        if mode == 'marginal':
            return self.emb[torch.randint(0, n, (labels.shape[0],), device=labels.device)]
        if mode == 'noise':   # non-causal control: same perturbation scale, no confounder content
            e = self.emb[:n]
            return e.mean(0) + e.std(0) * torch.randn(labels.shape[0], e.shape[1], device=labels.device)
        out = torch.empty(labels.shape[0], self.emb.shape[1], device=labels.device)
        valid_lab = self.lab[:n]
        for i, y in enumerate(labels.tolist()):
            pool = torch.nonzero(valid_lab == y).flatten()
            j = pool[torch.randint(0, len(pool), (1,))] if len(pool) else torch.randint(0, n, (1,))
            out[i] = self.emb[j]
        return out
