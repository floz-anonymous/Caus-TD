"""Harness check: shared encoder + linear head, cross-entropy on labeled data (should match 'Supervised')."""
import torch.nn as nn
import torch.nn.functional as F
from .base import Method, Encoder, register


@register('refsup')
class RefSup(Method):
    def build(self):
        self.enc = Encoder(pretrained=not self.a.no_pretrained)
        self.head = nn.Linear(self.enc.d, 2)

    def logits(self, x):
        return self.head(self.enc(x))

    def features(self, x):
        return self.enc(x)

    def train_step(self, it, xl, yl, unl):
        loss = F.cross_entropy(self.logits(xl).float(), yl)
        return loss, {}
