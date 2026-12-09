"""AttrGuide (Zhao, Li, Liu, Du, "Boosting Ultrasound Image Classification via Attribute-Guided Dual-Branch Framework",
MICCAI 2026, LNCS 16886), re-implemented from the paper and the official code (github.com/zhaobo253-crypto/AttrGuide:
models/FetalAttributeClassifier.py, utils/losses.py, train_fetal_attribute_model.py, generate_attribute_embeddings.py)
following the specification AttrGuide.md.

Faithful parts: offline attribute anchors = CLIP ViT-B/32 text embeddings (open_clip 'ViT-B-32-quickgelu', pretrained='openai',
i.e. the OpenAI weights) of "an ultrasound image showing {attr}" for the UNIQUE phrases of the class table (first
occurrence order); fixed binary class-attribute matrix M (buffer); baseline branch z_cls = Dropout0.1(W_cls g);
shared visual projection W_v (dropout 0.4) for patches, attribute projection W_a (dropout 0.2), both L2-normalised;
patch-attribute cosine maps pooled by softmax_i(gamma*s), gamma = 2, l_k = sum_i w s / (1.2 tau) with learnable
tau (init 1); p = sigmoid(l); s_c = sum_k M p^2 / (sum_k M p + eps), z_attr = 20 (s_c - 0.5) (-1e6 for a class
without attributes); alpha = sigmoid(w_alpha), w_alpha init 0.7; z_fus = alpha z_cls/tau + (1-alpha) z_attr/tau;
L = 0.5 CE(z_fus) + 0.3 [MSE(p, m_y) + 0.2 (1 - cos(p, m_y))] + 0.2 BCE(l, m_y) (code weights, beta_cos = 0.2 as
released; the paper says 1); Adam lr 1e-4, wd 3e-4, StepLR x0.5 every iters/3 (= --use_scheduler);
inference argmax softmax(z_fus). Fully supervised: labeled 20 % split only (no unlabeled / synthetic data).

Declared deviations (shared protocol): shared frozen ImageNet ResNet-101 body + trainable 1x1 reduction to 512
(the official code fine-tunes the whole ResNet-101 with 2048-d features), so W_cls / W_v take 512-d inputs;
256-px grayscale inputs with our standard augmentations instead of Resize 256 / RandomCrop 224; 3,000 iterations at
labeled batch 16 instead of 100 epochs at batch 32; validation-based selection by the harness (balanced accuracy,
cluster-weighted) instead of best val accuracy.

INFERRED: patch-level design as in the paper's Eq. (1): patches = the 8x8 cells of the reduced layer4 map (N = 64)
and g = GAP (the released code keeps avgpool, collapsing the patch set to one vector); CLIP text features are
L2-normalised before W_a; "smart prompt" = phrases that already look like a sentence (>= 8 words or ending in '.')
are used raw (none in our table); tau is clamped at >= 1e-2 in the divisions as a numerical guard.

ATTRIBUTE TABLE (baselines/attrguide_attributes.json): an LLM DRAFT copied from the spec's illustrative PCOM table.
It MUST be reviewed by a clinician (Rotterdam / 2023 International PCOS Guideline ultrasound criteria) and
frozen before any test-fold evaluation. Results obtained with the unreviewed draft are provisional."""
import hashlib
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import Method, Encoder, register

ATTR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attrguide_attributes.json')
CLASS_ORDER = ('normal', 'pcom')               # label 0 = normal (PCOM-), label 1 = PCOM


def load_table(path=ATTR_FILE):
    tab = json.load(open(path))
    template = tab.get('_template', 'an ultrasound image showing {attr}')
    attrs, rows = [], []
    for c in CLASS_ORDER:
        rows.append(tab['classes'][c])
        for a in tab['classes'][c]:
            if a not in attrs:
                attrs.append(a)
    M = torch.zeros(len(CLASS_ORDER), len(attrs))
    for ci, r in enumerate(rows):
        for a in r:
            M[ci, attrs.index(a)] = 1.0
    prompts = [a if (len(a.split()) >= 8 or a.strip().endswith('.')) else template.format(attr=a) for a in attrs]
    return attrs, prompts, M


@torch.no_grad()
def clip_text_embed(prompts, cache_dir, device):
    key = hashlib.sha1(('ViT-B-32/openai\n' + '\n'.join(prompts)).encode()).hexdigest()[:12]
    fn = os.path.join(cache_dir, f'attrguide_clip_text_{key}.pt')
    if os.path.exists(fn):
        return torch.load(fn)
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai')
    tok = open_clip.get_tokenizer('ViT-B-32')
    model = model.to(device).eval()
    E = model.encode_text(tok(prompts).to(device)).float().cpu()
    del model
    E = F.normalize(E, dim=-1)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f'{fn}.{os.getpid()}.tmp'
    torch.save(E, tmp); os.replace(tmp, fn)          # atomic: parallel runs may race
    return E


@register('attrguide')
class AttrGuide(Method):
    def build(self):
        d = 512
        self.enc = Encoder(d, pretrained=not self.a.no_pretrained)
        self.attrs, self.prompts, M = load_table(self.opts.get('table', ATTR_FILE))
        E = clip_text_embed(self.prompts, self.ctx['od'], self.dev)
        self.register_buffer('M', M)                                # fixed class-attribute matrix
        self.register_buffer('E', E)                                # K x 512 CLIP text anchors
        self.gamma = self.opt('gamma', 2.0)
        self.beta_cos = self.opt('beta_cos', 0.2)
        self.W_cls = nn.Linear(d, 2); self.drop_cls = nn.Dropout(0.1)
        self.W_v = nn.Linear(d, 512); self.drop_v = nn.Dropout(0.4)
        self.W_a = nn.Linear(E.shape[1], 512); self.drop_a = nn.Dropout(0.2)
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.w_alpha = nn.Parameter(torch.tensor(0.7))
        step = max(1, self.a.iters // 3)
        self.lr_lambda = lambda it: 0.5 ** (it // step)

    def make_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.opt('lr', 1e-4), betas=(0.9, 0.999), weight_decay=self.opt('wd', 3e-4))

    def forward_all(self, x):
        Fm = self.enc.fmap(x)                                       # B x 512 x 8 x 8
        v = Fm.flatten(2).transpose(1, 2)                           # B x N x 512 patches
        g = Fm.mean((2, 3))
        z_cls = self.drop_cls(self.W_cls(g)).float()
        vt = F.normalize(self.drop_v(self.W_v(v)).float(), dim=-1)
        et = F.normalize(self.drop_a(self.W_a(self.E.to(v.dtype))).float(), dim=-1)
        s = torch.einsum('bnd,kd->bkn', vt, et)                     # B x K x N cosine maps
        w = torch.softmax(self.gamma * s, dim=-1)
        tau = self.tau.float().clamp(min=1e-2)
        l = (w * s).sum(-1) / (1.2 * tau)                           # attribute logits B x K
        p = torch.sigmoid(l)
        num = p.pow(2) @ self.M.t(); den = p @ self.M.t() + 1e-6
        z_attr = 20.0 * (num / den - 0.5)
        z_attr = torch.where(self.M.sum(1)[None] > 0, z_attr, torch.full_like(z_attr, -1e6))
        a = torch.sigmoid(self.w_alpha.float())
        z_fus = a * z_cls / tau + (1 - a) * z_attr / tau
        return z_fus, l, p, g

    def logits(self, x):
        return self.forward_all(x)[0]

    def features(self, x):
        return self.enc(x)

    def train_step(self, it, xl, yl, unl):
        z, l, p, _ = self.forward_all(xl)
        m = self.M[yl]                                              # attribute targets from class labels only
        l_fus = F.cross_entropy(z, yl)
        l_ap = F.binary_cross_entropy_with_logits(l, m)
        l_reg = F.mse_loss(p, m) + self.beta_cos * (1 - F.cosine_similarity(p, m, dim=1)).mean()
        loss = 0.5 * l_fus + 0.3 * l_reg + 0.2 * l_ap
        return loss, {'fus': l_fus.item(), 'reg': l_reg.item(), 'attr': l_ap.item(),
                      'alpha': torch.sigmoid(self.w_alpha).item()}
