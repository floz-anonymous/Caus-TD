"""Common interface for re-implemented baselines (Table II). Every method trains under the SAME protocol as
Caus-TD: same cluster-level splits, labeled subset, frozen ImageNet ResNet-101 body (+ trainable layers the method
defines), 3,000 iterations, labeled batch 16 / unlabeled batch 32, AdamW + warm-up/cosine, validation-based selection."""
import copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from caustd.models.cats import Backbone

REGISTRY = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls; cls.NAME = name
        return cls
    return deco


class Encoder(nn.Module):
    """Shared feature extractor: frozen ResNet-101 body -> 1x1 reduce (trainable) -> B x d x 8 x 8 map."""
    def __init__(self, d=512, pretrained=True):
        super().__init__()
        self.bb = Backbone(d, pretrained)
        del self.bb.cha, self.bb.pos            # Caus-TD-specific attention: not part of the baselines
        self.d = d

    def fmap(self, x):
        """Frozen ResNet-101 body (no Caus-TD attention modules) + trainable 1x1 reduction."""
        with torch.no_grad():
            f = self.bb.body(x)
        return self.bb.reduce(f)

    def train(self, mode=True):
        super().train(mode)
        self.bb.body.eval()                     # frozen BN statistics, as for Caus-TD
        return self

    def forward(self, x):                      # pooled feature B x d
        return self.fmap(x).mean((2, 3))


def ema_(target, source, m):
    with torch.no_grad():
        for pt, ps in zip(target.parameters(), source.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for bt, bs in zip(target.buffers(), source.buffers()):
            bt.copy_(bs)


def sigmoid_rampup(it, length):
    if length == 0:
        return 1.0
    p = min(1.0, it / length)
    return math.exp(-5 * (1 - p) ** 2)


class Method(nn.Module):
    """Subclasses set needs_unlabeled and implement build(), train_step(), logits().
    ctx: dict with dev, args, n_cls, cache, S (splits), opts (method-specific key=value strings)."""
    needs_unlabeled = False
    n_unl_views = 2                             # weak + strong

    def __init__(self, ctx):
        super().__init__()
        self.ctx, self.dev, self.a, self.opts = ctx, ctx['dev'], ctx['args'], ctx['opts']
        self.build()

    def opt(self, key, default, cast=float):
        return cast(self.opts.get(key, default))

    # --- to implement
    def build(self): raise NotImplementedError
    def train_step(self, it, xl, yl, unl):     # returns (loss, logs dict)
        raise NotImplementedError
    def logits(self, x): raise NotImplementedError

    # --- optional hooks
    def pretrain(self):                         # multi-stage methods (generators, dictionaries)
        pass
    def after_step(self, it):                   # EMA updates etc.
        pass
    def features(self, x):                      # for probes
        return None
    def eval_model(self):                       # module used at test time (e.g., EMA teacher)
        return self
