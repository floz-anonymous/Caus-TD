"""Metrics, acquisition-style perturbations (invariance test) and confounder-leakage probe."""
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset

from .data import to_tensor3


def cluster_weights(clusters):
    """1 / (size of the image's duplicate cluster within this evaluation set): every source scan counts once.
    PCOS-US / PCOSGen contain clusters of hundreds of augmented copies of one scan (see results/audit.txt)."""
    c = pd.Series(np.asarray(clusters))
    return (1.0 / c.map(c.value_counts())).to_numpy(float)


def metrics(y, p, thr=0.5, w=None):
    """Image-level metrics if w is None; with w = cluster_weights(...) every duplicate cluster counts once."""
    y, p = np.asarray(y), np.asarray(p)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    yh = (p >= thr).astype(int)
    tn = w[(yh == 0) & (y == 0)].sum(); fp = w[(yh == 1) & (y == 0)].sum()
    out = dict(acc=accuracy_score(y, yh, sample_weight=w), bacc=balanced_accuracy_score(y, yh, sample_weight=w),
               precision=precision_score(y, yh, zero_division=0, sample_weight=w),
               recall=recall_score(y, yh, zero_division=0, sample_weight=w),
               specificity=tn / max(tn + fp, 1e-12), f1=f1_score(y, yh, zero_division=0, sample_weight=w),
               n=int(len(y)), n_eff=float(w.sum()))
    out['auc'] = roc_auc_score(y, p, sample_weight=w) if len(set(y.tolist())) == 2 else float('nan')
    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------- perturbations
def _speckle(img, sigma, rng):
    a = np.asarray(img).astype(np.float32) / 255.0
    a = a * (1 + sigma * rng.standard_normal(a.shape).astype(np.float32))
    return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


def _overlay(img, rng):
    """Burned-in annotations typical of web-sourced scans: text + caliper crosses."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(3):
        x, y = rng.integers(0, w - 60), rng.integers(0, h - 12)
        d.text((int(x), int(y)), f'{rng.integers(1, 99)}.{rng.integers(0, 9)} mm', fill=255)
    for _ in range(2):
        x, y = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
        d.line((x - 5, y, x + 5, y), fill=255); d.line((x, y - 5, x, y + 5), fill=255)
    return img


PERTURBATIONS = {
    'gain_low': lambda im, r: ImageEnhance.Brightness(im).enhance(0.7),
    'gain_high': lambda im, r: ImageEnhance.Brightness(im).enhance(1.3),
    'contrast_low': lambda im, r: ImageEnhance.Contrast(im).enhance(0.6),
    'speckle': lambda im, r: _speckle(im, 0.25, r),
    'blur': lambda im, r: im.filter(ImageFilter.GaussianBlur(2)),
    'overlay': lambda im, r: _overlay(im, r),
}


# ------------------------------------------------- counterfactual acquisition harmonisation
_REF_CDF = None


def set_harmonize_reference(frame, cache, n=400, seed=0):
    """Reference intensity CDF pooled over (up to n) TRAINING images of both classes - no test data."""
    global _REF_CDF
    paths = frame.path.sample(min(n, len(frame)), random_state=seed).tolist()
    h = np.zeros(256)
    for p in paths:
        h += np.bincount(np.asarray(cache.get(p)).ravel(), minlength=256)
    _REF_CDF = np.cumsum(h) / h.sum()


def _harmonize(img, rng):
    """Remove acquisition cues: match the grey-level histogram to the pooled training reference and re-encode
    as JPEG (quality 50), so brightness / black-border / compression no longer differ between sources."""
    import io
    a = np.asarray(img)
    cdf = np.cumsum(np.bincount(a.ravel(), minlength=256)) / a.size
    lut = np.searchsorted(_REF_CDF, cdf).clip(0, 255).astype(np.uint8)
    out = Image.fromarray(lut[a])
    buf = io.BytesIO(); out.save(buf, format='JPEG', quality=50); buf.seek(0)
    return Image.open(buf).convert('L')


def acquisition_attributes(frame, cache):
    """Binary acquisition attributes, median-split WITHIN each class so they are not proxies of the label."""
    rows = []
    for p in frame.path:
        a = np.asarray(cache.get(p), dtype=np.float32)
        rows.append((a.mean(), (a < 10).mean()))
    att = pd.DataFrame(rows, columns=['brightness', 'black_fraction'], index=frame.index)
    out = {}
    for c in att.columns:
        med = att[c].groupby(frame.label).transform('median')
        out[c] = (att[c] > med).astype(int).to_numpy()
    return out


class EvalSet(Dataset):
    def __init__(self, frame, cache, out=256, perturb=None, seed=0):
        self.p, self.y = frame.path.tolist(), frame.label.astype(int).tolist()
        self.cache, self.out, self.perturb, self.seed = cache, out, perturb, seed

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC)
        if self.perturb:
            fn = _harmonize if self.perturb == 'harmonize' else PERTURBATIONS[self.perturb]
            img = fn(img, np.random.default_rng(self.seed * 100003 + i))
        return to_tensor3(img, self.out), self.y[i], i


@torch.no_grad()
def predict(model, frame, cache, dev, perturb=None, bs=64, workers=4, return_feats=False):
    model.eval()
    dl = DataLoader(EvalSet(frame, cache, perturb=perturb), batch_size=bs, shuffle=False, num_workers=workers)
    probs, feats_cau, feats_con = [], [], []
    for x, _, _ in dl:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            o = model(x.to(dev, non_blocking=True))
        probs.append(torch.softmax(o['mu_cau'].float(), 1)[:, 1].cpu())
        if return_feats:
            feats_cau.append(o['f_cau'].float().cpu())
            if 'f_con' in o:
                feats_con.append(o['f_con'].float().cpu())
    p = torch.cat(probs).numpy()
    if not return_feats:
        return p
    fc = torch.cat(feats_cau).numpy()
    fn = torch.cat(feats_con).numpy() if feats_con else None
    return p, fc, fn


def probe_auc(train_x, train_y, test_x, test_y):
    """Linear probe: how much label information a frozen feature carries (test AUC)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(train_x, train_y)
    return float(roc_auc_score(test_y, clf.predict_proba(test_x)[:, 1]))
