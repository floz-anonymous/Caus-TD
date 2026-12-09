"""Computation analysis for every method: parameters (total, trainable) and inference latency on one
dedicated H200 (bf16 autocast, 256x256 input; batch 1 and 64; 30 warm-up + 100 timed passes, CUDA-synchronised).
Weights do not affect latency, so methods are built on a real split (PCOSGen fold 0) without running pretrain().
Training cost per run is read from the result.json files of the full runs (median train + pre-train minutes)."""
import argparse, glob, importlib, json, os, pkgutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
import torch
from caustd import data as D
from caustd.models.cats import CaTSNet
from caustd.utils import load_cfg, out_dir
import baselines
from baselines.base import REGISTRY
for m in pkgutil.iter_modules(baselines.__path__):
    if m.name != 'base':
        importlib.import_module(f'baselines.{m.name}')

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--out', default='results/compute_all.md')
a = ap.parse_args()
dev = torch.device('cuda'); torch.backends.cudnn.benchmark = True
cfg = load_cfg(a.config); od = out_dir(cfg)
man = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(man.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(man, 'PCOSGen', 0, cfg, seed=0)
weak, strong = D.make_transforms()


class A:                                       # minimal args namespace expected by Method.build()
    iters, bs_lab, bs_unl, lr, wd, workers, no_pretrained, seed = 3000, 16, 32, 3e-4, 1e-2, 2, False, 0
    dataset, fold, protocol, tag, labeled_fraction, eval_every = 'PCOSGen', 0, 'within', '', None, 250


@torch.no_grad()
def latency(fn, b, n=100, warm=30):
    x = torch.randn(b, 3, 256, 256, device=dev)
    for _ in range(warm):
        fn(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def train_cost(method, tag=''):
    mins = []
    for f in glob.glob(os.path.join(od, 'runs', f'{method}{"_" + tag if tag else ""}__*__*__s*', 'result.json')):
        r = json.load(open(f))
        mins.append(r.get('train_minutes', 0) + r.get('pretrain_minutes', 0))
    return float(np.median(mins)) if mins else float('nan'), len(mins)


rows = []
specs = [(n, None) for n in sorted(REGISTRY) if n != 'refsup'] + [('caustd', True), ('sup', False)]
for name, causal in specs:
    try:
        if name in ('caustd', 'sup'):
            m = CaTSNet(causal=causal, pretrained=True).to(dev).eval()
            fn = lambda x, m=m: m(x)['mu_cau']
            model = m
        else:
            ctx = dict(dev=dev, args=A, cfg=cfg, cache=cache, S=S, opts={}, n_cls=2, rdir='/tmp', od=od,
                       fold_name='fold0', run='latency', weak=weak, strong=strong)
            meth = REGISTRY[name](ctx).to(dev).eval()
            model = meth.eval_model()
            fn = lambda x, mm=model: mm.logits(x)
        def run(x, fn=fn):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return fn(x)
        tot = sum(p.numel() for p in model.parameters()) / 1e6
        trn = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        l1, l64 = latency(run, 1), latency(run, 64)
        tm, nrun = train_cost(name)
        rows.append(dict(method=name, params_total_M=round(tot, 2), params_trainable_M=round(trn, 2),
                         ms_per_image_bs1=round(l1, 2), ms_per_image_bs64=round(l64 / 64, 3),
                         median_train_min_per_run=round(tm, 1), runs=nrun))
        print(rows[-1], flush=True)
        del model
        torch.cuda.empty_cache()
    except Exception as e:                      # report, never silently drop a method
        rows.append(dict(method=name, error=f'{type(e).__name__}: {e}'[:200])); print(rows[-1], flush=True)
df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
try:
    body = df.to_markdown(index=False)
except ImportError:                             # tabulate not installed
    body = df.to_string(index=False)
open(a.out, 'w').write('# Computation analysis (one dedicated H200, bf16, 256x256)\n\n' + body + '\n')
print(df.to_string(index=False))
