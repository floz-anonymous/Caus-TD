"""Manifest building, duplicate audit, cluster-level folds, cached datasets and augmentations."""
import hashlib
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
def X(p):
    return os.path.expandvars(os.path.expanduser(p))


# =============================================================== loading raw datasets
def list_images(folder):
    out = []
    for root, _, files in os.walk(X(folder)):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return out


def load_folders(name, spec):
    """Label = name of the class FOLDER (never a filename substring)."""
    rows = []
    for sub, lab in spec['classes'].items():
        d = os.path.join(X(spec['path']), sub)
        if not os.path.isdir(d):
            raise FileNotFoundError(f'[{name}] class folder not found: {d}')
        rows += [dict(path=p, dataset=name, label=int(lab), raw_label=sub) for p in list_images(d)]
    return rows


def read_table(path):
    path = X(path)
    return pd.read_excel(path) if path.lower().endswith(('.xlsx', '.xls')) else pd.read_csv(path)


def load_table(name, spec, verbose=True):
    rows = []
    for k, rel in enumerate(spec['releases']):
        df = read_table(rel['labels'])
        # PCOSGen: long sentence headers and trailing spaces in the test CSV values -> strip, then rename
        df.columns = [str(c).strip() for c in df.columns]
        for c in df.columns:   # no dtype check: pandas>=3 stores text as 'str', not object
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
        df = df.rename(columns=spec.get('rename', {}))
        if verbose:
            print(f'[{name}] {rel["labels"]}: {len(df)} rows, columns = {list(df.columns)}')
            for c in df.columns:
                if c != spec['name_col'] and df[c].nunique() <= 10:
                    print(f'      {c!r}: {df[c].value_counts(dropna=False).to_dict()}')
        files = {}
        for p in list_images(rel['images']):
            files.setdefault(os.path.basename(p), p)
        pos = set(df.query(spec['positive']).index)
        neg = set(df.query(spec['negative']).index)
        both = pos & neg
        if both:
            raise ValueError(f'[{name}] {len(both)} rows match both positive and negative rules')
        missing = dropped = 0
        for i, r in df.iterrows():
            fn = os.path.basename(str(r[spec['name_col']]))
            if fn not in files:
                missing += 1
                continue
            if i in pos:
                lab = 1
            elif i in neg:
                lab = 0
            else:
                dropped += 1
                continue
            raw = '|'.join(f'{c}={r[c]}' for c in df.columns if c != spec['name_col'])
            rows.append(dict(path=files[fn], dataset=name, label=lab, raw_label=raw, release=k))
        if verbose:
            print(f'[{name}] release {k}: kept {len(df) - missing - dropped}, '
                  f'dropped by rule {dropped}, label rows without image {missing}, '
                  f'images without label row {len(files) - (len(df) - missing)}')
    return rows


def load_all(cfg, verbose=True):
    rows = []
    for name, spec in cfg['datasets'].items():
        if spec['type'] == 'folders':
            r = load_folders(name, spec)
        elif spec['type'] == 'table':
            r = load_table(name, spec, verbose)
        else:
            raise ValueError(spec['type'])
        for x in r:
            x['external_only'] = bool(spec.get('external_only', False))
        rows += r
    return pd.DataFrame(rows)


# =============================================================== duplicate audit
def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def phash64(path):
    import imagehash
    return int(str(imagehash.phash(Image.open(path).convert('L'), hash_size=8)), 16)


_POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def close_pairs(hashes, max_t, chunk=512):
    h = np.array(hashes, dtype=np.uint64)
    n = len(h)
    out = []
    for s in range(0, n, chunk):
        x = np.bitwise_xor(h[s:s + chunk, None], h[None, :])
        d = _POP[x.view(np.uint8)].reshape(x.shape[0], n, 8).sum(-1)
        ii, jj = np.nonzero(d <= max_t)
        keep = (ii + s) < jj
        out += list(zip((ii + s)[keep].tolist(), jj[keep].tolist(), d[ii[keep], jj[keep]].tolist()))
    return out


def union_find_clusters(n, pairs, t, md5s):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = {}
    for i, m in enumerate(md5s):
        if m in first:
            union(first[m], i)
        else:
            first[m] = i
    for i, j, d in pairs:
        if d <= t:
            union(i, j)
    return np.array([find(i) for i in range(n)])


def audit_report(df, pairs, thresholds=(0, 2, 4, 6, 8, 10, 12, 14)):
    """Text report: unique counts, label conflicts, cross-dataset sharing, leakage of image-level splits."""
    from sklearn.model_selection import train_test_split
    lines = []
    for t in thresholds:
        cl = union_find_clusters(len(df), pairs, t, df.md5.tolist())
        parts = []
        for ds, sub in df.groupby('dataset'):
            g = pd.DataFrame({'c': cl[sub.index], 'y': sub.label.values}).groupby('c').y
            maj = g.agg(lambda s: Counter(s).most_common(1)[0][0])
            parts.append(f'{ds}: {g.ngroups} uniq ({(maj == 1).sum()}+/{(maj == 0).sum()}-), '
                         f'conflicts {(g.nunique() > 1).sum()}')
        shared = pd.Series(df.dataset.values).groupby(cl).nunique()
        n_shared = int((shared > 1).sum())
        # leakage of an image-level stratified 80/20 split (what the original code did)
        nbr = defaultdict(set)
        for i, j, d in pairs:
            if d <= t:
                nbr[i].add(j); nbr[j].add(i)
        for _, idx in df.groupby('md5').groups.items():
            idx = list(idx)
            for a in idx:
                nbr[a].update(b for b in idx if b != a)
        leak = []
        for ds, sub in df[~df.external_only].groupby('dataset'):
            v = []
            for sd in range(5):
                tr, te = train_test_split(sub.index.values, test_size=0.2, stratify=sub.label, random_state=sd)
                trs = set(tr)
                v.append(100 * np.mean([len(nbr[i] & trs) > 0 for i in te]))
            leak.append(f'{ds} {np.mean(v):.1f}%')
        lines.append(f't<={t:2d} | ' + ' | '.join(parts) + f' | clusters shared across datasets: {n_shared}'
                     f' | image-split test images with a train duplicate: ' + ', '.join(leak))
    return '\n'.join(lines)


# =============================================================== folds
def assign_folds(df, cfg):
    """Cluster-level stratified group folds for development datasets.
    Columns added: fold (0..K-1, -1 for external), and per fold k the role of each image is
    derived later by `split_for_fold`."""
    from sklearn.model_selection import StratifiedGroupKFold
    df['fold'] = -1
    for ds, sub in df[~df.external_only].groupby('dataset'):
        sgkf = StratifiedGroupKFold(n_splits=cfg['folds'], shuffle=True, random_state=cfg['fold_seed'])
        for k, (_, te) in enumerate(sgkf.split(sub, sub.label, groups=sub.cluster)):
            df.loc[sub.index[te], 'fold'] = k
    return df


def _group_subset(sub, frac, seed):
    """Pick ~frac of the rows of `sub` by whole clusters, stratified by cluster majority label."""
    rng = np.random.RandomState(seed)
    g = sub.groupby('cluster').label.agg(lambda s: Counter(s).most_common(1)[0][0])
    chosen = []
    for lab in (0, 1):
        cl = g[g == lab].index.values.copy()
        rng.shuffle(cl)
        sizes = sub[sub.cluster.isin(cl)].groupby('cluster').size().reindex(cl).values
        target = frac * sizes.sum()
        csum = np.cumsum(sizes)
        k = int(np.searchsorted(csum, target)) + 1
        chosen += list(cl[:max(1, k)])
    return sub.cluster.isin(chosen)


def split_for_fold(df, dataset, fold, cfg, seed=0, protocol='within'):
    """Return dict role -> DataFrame for one run.
    within: test = fold k of `dataset`; train pool = other folds of `dataset`.
    cross : train pool = all of `dataset` (excluding clusters shared with the target); test = other dev dataset.
    external test = OvUS-301 always. Val / labeled subsets are cluster-level and depend on `seed`."""
    dev = df[(df.dataset == dataset) & ~df.external_only]
    if protocol == 'within':
        test = dev[dev.fold == fold]
        pool = dev[dev.fold != fold]
    elif protocol == 'cross':
        other = df[(df.dataset != dataset) & ~df.external_only]
        shared = set(dev.global_cluster) & set(other.global_cluster)
        pool = dev[~dev.global_cluster.isin(shared)]
        test = other[~other.global_cluster.isin(shared)]
    else:
        raise ValueError(protocol)
    is_val = _group_subset(pool, cfg['val_fraction'], seed=1000 + seed + 17 * max(fold, 0))
    val, train = pool[is_val], pool[~is_val]
    is_lab = _group_subset(train, cfg['labeled_fraction'], seed=2000 + seed + 17 * max(fold, 0))
    ext = df[df.external_only]
    # an external image that duplicates a training image is removed from the external test
    ext = ext[~ext.global_cluster.isin(set(pool.global_cluster))]
    return dict(labeled=train[is_lab], unlabeled=train[~is_lab], val=val, test=test, external=ext,
                train_all=train)


# =============================================================== image cache + datasets
class ImageCache:
    """All images resized once to SxS grayscale uint8, kept in RAM (a few hundred MB)."""

    def __init__(self, paths, size, cache_file=None):
        self.size = size
        self.index = {p: i for i, p in enumerate(paths)}
        if cache_file and os.path.exists(cache_file):
            z = np.load(cache_file, allow_pickle=True)
            if list(z['paths']) == list(paths):
                self.arr = z['arr']
                return
        self.arr = np.zeros((len(paths), size, size), dtype=np.uint8)
        for i, p in enumerate(paths):
            self.arr[i] = np.asarray(Image.open(p).convert('L').resize((size, size), Image.BICUBIC))
        if cache_file:
            np.savez(cache_file, arr=self.arr, paths=np.array(paths, dtype=object))

    def get(self, path):
        return Image.fromarray(self.arr[self.index[path]])


IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def to_tensor3(img, out=256):
    import torchvision.transforms.functional as TF
    if img.size != (out, out):
        img = img.resize((out, out), Image.BICUBIC)
    t = TF.to_tensor(img).repeat(3, 1, 1)
    return TF.normalize(t, IMNET_MEAN, IMNET_STD)


def make_transforms(out=256):
    import torchvision.transforms as T
    weak = T.Compose([T.RandomHorizontalFlip(), T.RandomCrop(out, padding=int(out * 0.125), padding_mode='reflect')])
    strong = T.Compose([T.RandomHorizontalFlip(), T.RandomCrop(out, padding=int(out * 0.125), padding_mode='reflect'),
                        T.RandAugment(num_ops=2, magnitude=10)])
    return weak, strong


class LabeledSet(Dataset):
    def __init__(self, frame, cache, tf, out=256):
        self.p, self.y = frame.path.tolist(), frame.label.astype(int).tolist()
        self.cache, self.tf, self.out = cache, tf, out

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = self.cache.get(self.p[i]).resize((self.out, self.out), Image.BICUBIC)
        if self.tf is not None:
            img = self.tf(img)
        return to_tensor3(img, self.out), self.y[i], i


class UnlabeledSet(Dataset):
    """Returns (weak view, strong view). `extra` = list of synthetic PIL-loadable paths."""

    def __init__(self, frame, cache, weak, strong, extra=(), out=256):
        self.items = [('c', p) for p in frame.path.tolist()] + [('f', p) for p in extra]
        self.cache, self.weak, self.strong, self.out = cache, weak, strong, out

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        kind, p = self.items[i]
        img = self.cache.get(p) if kind == 'c' else Image.open(p).convert('L')
        img = img.resize((self.out, self.out), Image.BICUBIC)
        return to_tensor3(self.weak(img), self.out), to_tensor3(self.strong(img), self.out)
