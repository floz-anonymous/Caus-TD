"""CystNet (Moral, Mustafi, Mustafi, Sahana, Scientific Reports 14:25012, 2024, "CystNet: An AI driven model for PCOS
detection using multilevel thresholding of ultrasound images"), re-implemented from the full open-access text
(PMC11499604; no official code exists) following the specification CystNet.md. Fully supervised: labeled split only.

FAITHFUL (verified in the paper):
  * preprocessing / segmentation chain of Sec. "Image segmentation" + Fig. 4: Gaussian blur (Eq. 7-8, mu 0,
    sigma 0.85) -> global histogram equalisation (Eq. 9, T(i) = (L-1)/(NM) sum_{j<=i} H(j)) -> multilevel
    thresholding (Eq. 11, Segment_i = {p : T_{i-1} <= I(p) < T_i}) -> morphological processing (Eq. 12-13);
  * augmentation of Eq. 2-6: rotation U[-90, 90] deg, horizontal + vertical flip, zoom, width/height shift <= 20 %;
  * CystNet = ImageNet CNN branch (GAP feature) + convolutional autoencoder (Conv1-3 -> Flatten -> 1024-d encoding ->
    Reshape -> DeConv3-1, MSE reconstruction, Eq. 22-24, label-free), both feature vectors rescaled and concatenated;
  * Approach A head: dense layers + ReLU + dropout, sigmoid output, binary cross-entropy (Eq. 25-31), Adam.

INFERRED (the paper does not say; see spec Sec. 1-2):
  * multilevel thresholds = multi-level Otsu (Liao et al. 2001; the generalisation of the paper's Eq. 10), exhaustive
    search on the 256-bin histogram, K = 3 classes (`levels`); foreground = I >= T_1 (Fig. 4: only the darkest class,
    follicles / anechoic background, stays black); morphology = opening then closing, 5x5 square (`se`);
  * Gaussian kernel 5x5 renormalised; zoom U[0.8, 1.2]; border ("nearest") fill;
  * input pathway: CNN branch sees the blurred + equalised image, the CAE sees the final segmentation map
    (`enc_input`, `cae_input` switch this); CAE filter sizes (32/64/128, 3x3 stride 2, see CAE below);
  * "rescaling" = parameter-free per-vector standardisation (LayerNorm without affine) of each branch;
  * head 512 -> 256 -> 1 with dropout 0.5; CAE pretrained first (`cae_iters` = 1000, Adam 1e-3) on the labeled
    training images only, then frozen; classifier stage Adam lr 1e-3, no weight decay, constant LR (Keras defaults).

DECLARED DEVIATIONS:
  * InceptionNet V3 (2048-d) -> shared frozen ImageNet ResNet-101 body + trainable 1x1 reduction (512-d), for fairness;
  * watershed omitted (in the paper its output is a boundary overlay consumed by no later step); the Otsu binarisation
    step is a displayed intermediate (levels=2 reproduces it);
  * 256 px instead of 224; harness weak flip/crop applied before the paper's augmentation;
  * Approach B (Random Forest on the features, the paper's best) not used: the harness needs differentiable logits
    and validation-based selection; 5-fold CV -> the suite's fixed cluster-level split.
The segmentation runs on GPU in float32 with integer histograms, shift-and-add convolution and max-pool morphology:
exact, deterministic, and identical for training and inference (logits() re-segments each input)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from caustd import data as D
from caustd.data import IMNET_MEAN, IMNET_STD
from .base import Method, Encoder, register


# ===================================================================== deterministic segmentation pipeline
def gaussian_blur(g, sigma=0.85, k=5):
    """Eq. 7-8, separable k x k Gaussian (mu = 0), reflect padding, kernel renormalised to sum 1."""
    r = k // 2
    w = torch.exp(-torch.arange(-r, r + 1, device=g.device, dtype=g.dtype) ** 2 / (2 * sigma ** 2))
    w = w / w.sum()
    H, W = g.shape[-2:]
    p = F.pad(g, (r, r, r, r), mode='reflect')
    h = sum(w[i] * p[..., :, i:i + W] for i in range(k))            # horizontal pass
    return sum(w[i] * h[..., i:i + H, :] for i in range(k))          # vertical pass


def histogram256(q):
    """q: (B, N) int64 in [0, 255] -> (B, 256) int64 counts (exact)."""
    h = torch.zeros(q.shape[0], 256, dtype=torch.int64, device=q.device)
    return h.scatter_add_(1, q, torch.ones_like(q))


def hist_equalise(q):
    """Eq. 9: T(i) = round((L-1)/(N M) * sum_{j<=i} H(j)), L = 256; q (B, N) int64 -> (B, N) int64."""
    cdf = histogram256(q).cumsum(1).double()
    T = torch.round(255.0 * cdf / q.shape[1]).long().clamp_(0, 255)
    return T.gather(1, q)


def multi_otsu(q, levels=3):
    """Multi-level Otsu (exhaustive): thresholds t_1 < ... < t_{K-1} (bin indices) maximising the between-class
    variance sum_k w_k mu_k^2 (- mu_T^2, constant). Classes [t_{i-1}, t_i) as in Eq. 11. levels in {2, 3}."""
    h = histogram256(q).double()
    p = h / h.sum(1, keepdim=True)
    i = torch.arange(256, device=q.device, dtype=torch.float64)
    z = torch.zeros(len(p), 1, dtype=torch.float64, device=q.device)
    P = torch.cat([z, p.cumsum(1)], 1)                               # P[:, t] = sum_{j<t} p_j   (B, 257)
    S = torch.cat([z, (p * i).cumsum(1)], 1)

    def term(w, s):                                                  # s^2 / w, 0 for empty classes
        return torch.where(w > 1e-12, s * s / w.clamp_min(1e-12), torch.zeros_like(w))
    t = torch.arange(257, device=q.device)
    if levels == 2:
        obj = term(P, S) + term(1 - P, S[:, -1:] - S)
        obj[:, (t < 1) | (t > 255)] = -float('inf')
        return obj.argmax(1, keepdim=True)                           # first maximum -> deterministic ties
    if levels != 3:
        raise ValueError('levels must be 2 or 3')
    P1, S1, P2, S2 = P[:, :, None], S[:, :, None], P[:, None, :], S[:, None, :]
    obj = term(P1, S1) + term(P2 - P1, S2 - S1) + term(1 - P2, S[:, -1, None, None] - S2)
    valid = (t[:, None] >= 1) & (t[:, None] < t[None, :]) & (t[None, :] <= 255)
    obj = obj.masked_fill(~valid, -float('inf')).flatten(1)
    idx = obj.argmax(1)
    return torch.stack([idx // 257, idx % 257], 1)                   # (B, 2): t_1, t_2


def morph_open_close(m, k=5):
    """Eq. 12-13: opening (erosion then dilation) followed by closing (dilation then erosion), k x k square SE."""
    dil = lambda x: F.max_pool2d(x, k, 1, k // 2)
    ero = lambda x: -F.max_pool2d(-x, k, 1, k // 2)
    return ero(dil(dil(ero(m))))


# ===================================================================== convolutional autoencoder (Fig. 5)
class CAE(nn.Module):
    """Conv1-3 -> Flatten -> Encoding (1024) -> Reshape -> DeConv3-1, sigmoid output (Eq. 22-23). Sizes INFERRED."""
    def __init__(self, in_ch=1, code=1024, res=256):
        super().__init__()
        s = res // 32                                                # 256 -> 8
        self.s = s
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.ReLU(True), nn.MaxPool2d(2),     # Conv1  -> res/4
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(True), nn.MaxPool2d(2),        # Conv2  -> res/16
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(True),                        # Conv3  -> res/32
            nn.Flatten(), nn.Linear(128 * s * s, code), nn.ReLU(True))         # Encoding
        self.fc = nn.Sequential(nn.Linear(code, 128 * s * s), nn.ReLU(True))
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True), nn.Upsample(scale_factor=2),   # DeConv3
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True), nn.Upsample(scale_factor=2),    # DeConv2
            nn.ConvTranspose2d(32, in_ch, 4, 2, 1), nn.Sigmoid())                              # DeConv1

    def encode(self, x):
        return self.enc(x)

    def forward(self, x):
        return self.dec(self.fc(self.enc(x)).view(len(x), 128, self.s, self.s))


@register('cystnet')
class CystNet(Method):
    lr_schedule = 'constant'

    def build(self):
        self.levels = int(self.opt('levels', 3))
        self.fg_level = int(self.opt('fg_level', 1))                # foreground = I >= T_fg_level
        self.se = int(self.opt('se', 5))
        self.sigma, self.gk = self.opt('sigma', 0.85), int(self.opt('gk', 5))
        self.paper_aug = bool(int(self.opt('paper_aug', 1)))
        self.zoom = self.opt('zoom', 0.2)
        self.enc_input = self.opts.get('enc_input', 'enhanced')     # enhanced | raw | seg
        self.cae_input = self.opts.get('cae_input', 'seg')          # seg | enhanced
        self.cae_iters = int(self.opt('cae_iters', 1000))
        self.enc = Encoder(512, pretrained=not self.a.no_pretrained)
        self.cae = CAE(1, 1024, 256)
        d = self.enc.d + 1024
        p = self.opt('dropout', 0.5)
        self.head = nn.Sequential(nn.Linear(d, 512), nn.ReLU(True), nn.Dropout(p),
                                  nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(p), nn.Linear(256, 1))
        self.register_buffer('mean', torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMNET_STD).view(1, 3, 1, 1))

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-3), weight_decay=self.opt('wd', 0.0))

    # ----------------------------------------------------------------- preprocessing (float32, no autocast)
    def gray(self, x):
        return (x[:, :1].float() * self.std[:, :1] + self.mean[:, :1]).clamp(0, 1)

    def augment(self, g):
        """Eq. 2-6: rotation U[-90,90] deg, h/v flips, zoom U[1-z, 1+z], shifts U[-20%, 20%], border fill."""
        B, dev = g.shape[0], g.device
        th = torch.empty(B, device=dev).uniform_(-math.pi / 2, math.pi / 2)
        Z = torch.empty(B, device=dev).uniform_(1 - self.zoom, 1 + self.zoom)
        fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        t = torch.empty(B, 2, device=dev).uniform_(-0.4, 0.4)          # 20 % of the side = 0.4 in [-1, 1] coords
        c, s = torch.cos(th) / Z, torch.sin(th) / Z
        A = torch.stack([torch.stack([c * fx, -s * fy, t[:, 0]], 1), torch.stack([s * fx, c * fy, t[:, 1]], 1)], 1)
        grid = F.affine_grid(A, list(g.shape), align_corners=False)
        return F.grid_sample(g, grid, mode='bilinear', padding_mode='border', align_corners=False)

    @torch.no_grad()
    def segment(self, g):
        """g (B,1,H,W) in [0,1] -> enhanced image e and segmentation map s, both (B,1,H,W) in [0,1]."""
        B, _, H, W = g.shape
        b = gaussian_blur(g, self.sigma, self.gk)
        q = torch.round(b * 255).long().clamp_(0, 255).view(B, -1)
        qe = hist_equalise(q)
        T = multi_otsu(qe, self.levels)
        m = (qe >= T[:, self.fg_level - 1:self.fg_level]).float().view(B, 1, H, W)
        s = morph_open_close(m, self.se)
        return (qe.float() / 255).view(B, 1, H, W), s

    def prep(self, x, aug=False):
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = self.gray(x)
            if aug and self.paper_aug:
                g = self.augment(g)
            e, s = self.segment(g)
        src = {'enhanced': e, 'raw': g, 'seg': s}
        return src[self.enc_input], src[self.cae_input], s

    def to_net(self, g):
        return (g.expand(-1, 3, -1, -1) - self.mean) / self.std

    # ----------------------------------------------------------------- CAE pretraining (label-free, labeled split)
    def pretrain(self):
        n = len(self.ctx['S']['labeled'])
        dl = DataLoader(D.LabeledSet(self.ctx['S']['labeled'], self.ctx['cache'], self.ctx['weak']),
                        batch_size=min(self.a.bs_lab, n), shuffle=True, drop_last=True, num_workers=self.a.workers)
        opt = torch.optim.Adam(self.cae.parameters(), lr=self.opt('cae_lr', 1e-3))
        self.cae.train()
        it, ema = 0, None
        while it < self.cae_iters:
            for x, _, _ in dl:
                _, c, _ = self.prep(x.to(self.dev, non_blocking=True), aug=True)
                with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
                    rec = self.cae(c)
                loss = F.mse_loss(rec.float(), c)                      # Eq. 24
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
                it += 1
                if it % 250 == 0 or it == self.cae_iters:
                    print(f'[cystnet CAE] it {it} mse {ema:.4f}', flush=True)
                if it >= self.cae_iters:
                    break
        for p in self.cae.parameters():                               # frozen feature extractor afterwards
            p.requires_grad_(False)

    # ----------------------------------------------------------------- model
    def fuse(self, x, aug=False):
        a, c, s = self.prep(x, aug)
        self._fg = s.mean().item() if aug else None                   # foreground fraction, logged during training
        f_i = self.enc(self.to_net(a))
        with torch.no_grad():
            f_a = self.cae.encode(c)
        return torch.cat([F.layer_norm(f_i.float(), f_i.shape[-1:]), F.layer_norm(f_a.float(), f_a.shape[-1:])], 1)

    def logits(self, x):
        z = self.head(self.fuse(x))
        return torch.cat([torch.zeros_like(z), z], 1)                 # softmax(.)[1] = sigmoid(z)

    def features(self, x):
        return self.fuse(x)

    def train(self, mode=True):
        super().train(mode)
        self.cae.eval()                                               # no BN/dropout inside; kept explicit
        return self

    def train_step(self, it, xl, yl, unl):
        z = self.head(self.fuse(xl, aug=True)).squeeze(1).float()
        loss = F.binary_cross_entropy_with_logits(z, yl.float())      # Eq. 31
        return loss, {'fg': self._fg}
