#!/usr/bin/env python3
"""Train / evaluate one re-implemented literature baseline under exactly the Caus-TD protocol
(same splits, labeled subset, cache, augmentations, iteration budget, validation-based model selection,
cluster-weighted metrics, external OvUS-301 test). Writes <out>/runs/<run>/result.json + predictions_*.csv in the
same schema as scripts/04_train_cats.py, so scripts/06_aggregate.py includes the baselines automatically.

  python scripts/07_train_baseline.py --config configs/data.yaml --method habit --dataset PCOSGen --fold 0 --seed 0
  method-specific options:  --opt key=value [--opt key=value ...]
"""
import argparse, importlib, math, os, pkgutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from caustd import data as D
from caustd import evaluate as E
from caustd.utils import device, load_cfg, out_dir, save_json, seed_all
import baselines
from baselines.base import REGISTRY

for m in pkgutil.iter_modules(baselines.__path__):           # import every baseline module -> fills REGISTRY
    if m.name != 'base':
        importlib.import_module(f'baselines.{m.name}')

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--method', required=True, choices=sorted(REGISTRY))
ap.add_argument('--dataset', default='PCOSGen')
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--protocol', default='within', choices=['within', 'cross'])
ap.add_argument('--tag', default='')
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--bs-lab', type=int, default=16)
ap.add_argument('--bs-unl', type=int, default=32)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--wd', type=float, default=1e-2)
ap.add_argument('--eval-every', type=int, default=250)
ap.add_argument('--labeled-fraction', type=float, default=None)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--no-pretrained', action='store_true', help='smoke tests only')
ap.add_argument('--opt', action='append', default=[], help='method-specific key=value')
a = ap.parse_args()

cfg = load_cfg(a.config)
if a.labeled_fraction is not None:
    cfg['labeled_fraction'] = a.labeled_fraction
fold_name = f'fold{a.fold}' if a.protocol == 'within' else 'cross'
run = f'{a.method}{("_" + a.tag) if a.tag else ""}__{a.dataset}__{fold_name}__s{a.seed}'
rdir = out_dir(cfg, 'runs', run)
if os.path.exists(os.path.join(rdir, 'result.json')):
    print(f'[skip] {run} already done'); sys.exit(0)
LOCK = os.path.join(rdir, 'RUNNING')                      # lets several GPU pools share one job list safely
if os.path.exists(LOCK):
    print(f'[skip] {run} is running in another pool'); sys.exit(0)
open(LOCK, 'w').write(str(os.getpid()))

seed_all(a.seed)
dev = device()
torch.backends.cudnn.benchmark = True
od = out_dir(cfg)
man = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(man.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(man, a.dataset, a.fold, cfg, seed=a.seed, protocol=a.protocol)
opts = dict(kv.split('=', 1) for kv in a.opt)
ctx = dict(dev=dev, args=a, cfg=cfg, cache=cache, S=S, opts=opts, n_cls=2, rdir=rdir, od=od,
           fold_name=fold_name, run=run)
weak, strong = D.make_transforms()
ctx['weak'], ctx['strong'] = weak, strong


def loader(ds, bs):
    return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=a.workers,
                      pin_memory=True, persistent_workers=a.workers > 0)


def forever(dl):
    while True:
        for b in dl:
            yield b


method = REGISTRY[a.method](ctx).to(dev)
print(f'{run}: labeled {len(S["labeled"])}, unlabeled {len(S["unlabeled"])}, val {len(S["val"])}, '
      f'test {len(S["test"])}, external {len(S["external"])}, opts {opts}', flush=True)
t_pre = time.time()
method.pretrain()                                            # e.g., train a generator / build a dictionary
pre_minutes = (time.time() - t_pre) / 60
lab_frame = getattr(method, 'lab_frame', None)
lab_frame = S['labeled'] if lab_frame is None else lab_frame
lab_ds = getattr(method, 'labeled_dataset', lambda: D.LabeledSet(lab_frame, cache, weak))()
lab_it = forever(loader(lab_ds, min(a.bs_lab, len(lab_ds))))
unl_it = None
if method.needs_unlabeled:
    unl_ds = getattr(method, 'unlabeled_dataset', lambda: D.UnlabeledSet(S['unlabeled'], cache, weak, strong))()
    unl_it = forever(loader(unl_ds, min(a.bs_unl, len(unl_ds))))

params = [p for p in method.parameters() if p.requires_grad]
opt = getattr(method, 'make_optimizer', lambda ps: torch.optim.AdamW(ps, lr=a.lr, weight_decay=a.wd))(params)
warm = max(1, int(0.03 * a.iters))
if hasattr(method, 'lr_lambda'):                                    # method's own published schedule
    sched = torch.optim.lr_scheduler.LambdaLR(opt, method.lr_lambda)
elif getattr(method, 'lr_schedule', 'cosine') == 'constant':
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1.0)
else:
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, a.iters) / a.iters)))
amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')


@torch.no_grad()
def predict(frame, perturb=None, return_feats=False):
    m = method.eval_model()
    method.eval()
    dl = DataLoader(E.EvalSet(frame, cache, perturb=perturb), batch_size=64, shuffle=False, num_workers=a.workers)
    ps, fs = [], []
    for x, _, _ in dl:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(**amp):
            lg = m.logits(x)
        ps.append(torch.softmax(lg.float(), 1)[:, 1].cpu())
        if return_feats:
            f = m.features(x)
            fs.append(f.float().cpu() if f is not None else torch.zeros(len(x), 1))
    p = torch.cat(ps).numpy()
    return (p, torch.cat(fs).numpy()) if return_feats else p


W_VAL = E.cluster_weights(S['val'].global_cluster.values)
best, best_state, best_it, hist = -1, None, -1, []
t0 = time.time()
for it in range(a.iters):
    method.train()
    xl, yl, _ = next(lab_it)
    xl, yl = xl.to(dev, non_blocking=True), yl.to(dev)
    unl = None
    if unl_it is not None:
        unl = [u.to(dev, non_blocking=True) for u in next(unl_it)]
    with torch.autocast(**amp):
        loss, logs = method.train_step(it, xl, yl, unl)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step(); sched.step()
    method.after_step(it)
    if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
        sc = E.metrics(S['val'].label.values, predict(S['val']), w=W_VAL)['bacc']
        hist.append(dict(it=it + 1, val_bacc=sc, loss=loss.item(), **{k: float(v) for k, v in logs.items()}))
        if sc > best:
            best, best_it = sc, it + 1
            best_state = {k: v.detach().clone() for k, v in method.state_dict().items()}
        print(f'it {it+1:5d} loss {loss.item():.4f} {logs} val_bacc {sc:.4f} (best {best:.4f}@{best_it}) '
              f'{(time.time()-t0)/60:.1f} min', flush=True)

method.load_state_dict(best_state)
res = dict(run=run, method=a.method, tag=a.tag, dataset=a.dataset, fold=a.fold, seed=a.seed, protocol=a.protocol,
           args=vars(a), opts=opts, best_val_bacc=best, best_iter=best_it, history=hist,
           n=dict(labeled=len(lab_frame), unlabeled=len(S['unlabeled']), synthetic=getattr(method, 'n_synthetic', 0),
                  val=len(S['val']), test=len(S['test']), external=len(S['external'])),
           train_minutes=(time.time() - t0) / 60, pretrain_minutes=pre_minutes,
           params_M=sum(p.numel() for p in method.eval_model().parameters()) / 1e6,
           trainable_params_M=sum(p.numel() for p in method.eval_model().parameters() if p.requires_grad) / 1e6)
for role in ('test', 'external'):
    fr = S[role]
    if len(fr) == 0:
        continue
    p = predict(fr)
    w = E.cluster_weights(fr.global_cluster.values)
    res[role] = E.metrics(fr.label.values, p, w=w)
    res[role + '_img'] = E.metrics(fr.label.values, p)
    pd.DataFrame(dict(path=fr.path.values, dataset=fr.dataset.values, cluster=fr.global_cluster.values,
                      label=fr.label.values, prob=p)).to_csv(os.path.join(rdir, f'predictions_{role}.csv'), index=False)
    if role == 'test':
        res['perturb'] = {}
        yhat = p >= 0.5
        for name in E.PERTURBATIONS:
            pp = predict(fr, perturb=name)
            m = E.metrics(fr.label.values, pp, w=w)
            m['flip_rate'] = float(np.average((pp >= 0.5) != yhat, weights=w))
            res['perturb'][name] = m
        E.set_harmonize_reference(S['train_all'], cache)          # counterfactual acquisition test
        ph = predict(fr, perturb='harmonize')
        m = E.metrics(fr.label.values, ph, w=w)
        m['flip_rate'] = float(np.average((ph >= 0.5) != yhat, weights=w))
        res['counterfactual_harmonize'] = m
save_json(res, os.path.join(rdir, 'result.json'))
os.remove(LOCK)
print('TEST', res.get('test'), '\nEXTERNAL', res.get('external'))
