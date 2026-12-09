#!/usr/bin/env python3
"""Stage 4: train one classifier run and evaluate it.

Methods (all share the same frozen ResNet-101 backbone, splits, budget and evaluation):
  caustd    : CaTS (causal decoder + confounder branch + backdoor intervention) + Mean-Teacher consistency
              on real unlabeled + ADiS synthetic images
  sup       : supervised only, labeled images, plain head
  mt        : Mean Teacher, plain head (component-matched baseline)
  fixmatch  : FixMatch, plain head (modern SSL baseline)
Ablation switches for caustd: --lambda-con 0, --lambda-b 0, --lambda-cr 0, --no-syn, --syn-set unfiltered,
  --bank-mode stratified, --no-causal (plain head + MT + synthetic).
Writes <out>/runs/<run_name>/result.json and predictions_*.csv; skips if result.json exists.
"""
import argparse, copy, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from caustd import data as D
from caustd import evaluate as E
from caustd.models.cats import CaTSNet, ConfounderBank
from caustd.utils import device, load_cfg, out_dir, save_json, seed_all

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/data.yaml')
ap.add_argument('--method', default='caustd', choices=['caustd', 'sup', 'mt', 'fixmatch'])
ap.add_argument('--dataset', default='PCOSGen')
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--protocol', default='within', choices=['within', 'cross'])
ap.add_argument('--tag', default='', help='suffix for ablation / sensitivity runs')
# optimisation
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--bs-lab', type=int, default=16)
ap.add_argument('--bs-unl', type=int, default=32)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--wd', type=float, default=1e-2)
ap.add_argument('--eval-every', type=int, default=250)
ap.add_argument('--ema', type=float, default=0.99)
ap.add_argument('--rampup', type=float, default=0.3, help='fraction of iters for sigmoid ramp-up of L_CR')
# CaTS
ap.add_argument('--lambda-con', type=float, default=1.0)
ap.add_argument('--lambda-b', type=float, default=1.0)
ap.add_argument('--lambda-cr', type=float, default=1.0)
ap.add_argument('--bank-size', type=int, default=1024)
ap.add_argument('--bank-mode', default='marginal', choices=['marginal', 'stratified', 'noise'])
ap.add_argument('--n-layers', type=int, default=6)
ap.add_argument('--n-queries', type=int, default=8)
ap.add_argument('--d-e', type=int, default=512)
ap.add_argument('--no-causal', action='store_true')
ap.add_argument('--no-syn', action='store_true')
ap.add_argument('--syn-set', default='kept', choices=['kept', 'unfiltered'])
ap.add_argument('--adis-tag', default='', help='use synthetic images from adis/<ds>__<fold><tag>')
ap.add_argument('--fm-threshold', type=float, default=0.95)
ap.add_argument('--labeled-fraction', type=float, default=None, help='override config (e.g. 1.0 = fully supervised)')
# misc
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--no-pretrained', action='store_true', help='smoke tests only')
ap.add_argument('--skip-extras', action='store_true', help='skip perturbation / probe tests')
ap.add_argument('--extra-tests', action='store_true', help='counterfactual harmonisation + acquisition probes')
ap.add_argument('--save-model', action='store_true', help='save the selected weights (figures: t-SNE, attention maps)')
a = ap.parse_args()

cfg = load_cfg(a.config)
if a.labeled_fraction is not None:
    cfg['labeled_fraction'] = a.labeled_fraction
uses_syn = a.method == 'caustd' and not a.no_syn
causal = a.method == 'caustd' and not a.no_causal
fold_name = f'fold{a.fold}' if a.protocol == 'within' else 'cross'
run = f'{a.method}{("_" + a.tag) if a.tag else ""}__{a.dataset}__{fold_name}__s{a.seed}'
rdir = out_dir(cfg, 'runs', run)
if os.path.exists(os.path.join(rdir, 'result.json')):
    print(f'[skip] {run} already done'); sys.exit(0)

seed_all(a.seed)
dev = device()
torch.backends.cudnn.benchmark = True
od = out_dir(cfg)
man = pd.read_csv(os.path.join(od, 'manifest.csv'))
cache = D.ImageCache(man.path.tolist(), cfg['image_cache_size'], os.path.join(od, 'image_cache.npz'))
S = D.split_for_fold(man, a.dataset, a.fold, cfg, seed=a.seed, protocol=a.protocol)
syn_paths = []
if uses_syn:
    sdir = os.path.join(od, 'adis', f'{a.dataset}__{fold_name}{a.adis_tag}')
    f = os.path.join(sdir, 'kept.csv' if a.syn_set == 'kept' else 'all.csv')
    if not os.path.exists(f):
        sys.exit(f'synthetic list missing: {f}  (run stage 2/3 first or pass --no-syn)')
    syn_paths = pd.read_csv(f).path.tolist()
print(f'{run}: labeled {len(S["labeled"])}, unlabeled real {len(S["unlabeled"])}, synthetic {len(syn_paths)}, '
      f'val {len(S["val"])}, test {len(S["test"])}, external {len(S["external"])}')

weak, strong = D.make_transforms()


def loader(ds, bs):
    return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=a.workers,
                      pin_memory=True, persistent_workers=a.workers > 0)


def forever(dl):
    while True:
        for b in dl:
            yield b


lab_frame = S['labeled'] if a.method != 'sup' or cfg['labeled_fraction'] < 1 else S['train_all']
lab_it = forever(loader(D.LabeledSet(lab_frame, cache, weak), min(a.bs_lab, len(lab_frame))))
need_unl = a.method in ('caustd', 'mt', 'fixmatch') and not (a.method == 'caustd' and a.lambda_cr == 0)
if need_unl:
    unl_ds = D.UnlabeledSet(S['unlabeled'], cache, weak, strong, extra=syn_paths)
    unl_it = forever(loader(unl_ds, min(a.bs_unl, len(unl_ds))))

model = CaTSNet(d_e=a.d_e, n_layers=a.n_layers, n_queries=a.n_queries, pretrained=not a.no_pretrained,
                causal=causal).to(dev).to(memory_format=torch.channels_last)
teacher = None
if a.method in ('caustd', 'mt'):
    teacher = copy.deepcopy(model)
    for p in teacher.parameters():
        p.requires_grad_(False)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
warm = max(1, int(0.03 * a.iters))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, a.iters) / a.iters)))
bank = ConfounderBank(a.bank_size, model.head_con.mlp[0].out_features, dev) if causal else None
amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')
uniform = None


@torch.no_grad()
def ema_update():
    for pt, ps in zip(teacher.parameters(), model.parameters()):
        pt.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
    for bt, bs_ in zip(teacher.buffers(), model.buffers()):
        bt.copy_(bs_)


def val_score(m):
    p = E.predict(m, S['val'], cache, dev, workers=a.workers)
    return E.metrics(S['val'].label.values, p, w=W_VAL)['bacc']   # cluster-weighted, like the test metric


W_VAL = E.cluster_weights(S['val'].global_cluster.values)


best, best_state, best_it, hist = -1, None, -1, []
t0 = time.time()
for it in range(a.iters):
    model.train()
    x, y, _ = next(lab_it)
    x, y = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last), y.to(dev)
    logs = {}
    with torch.autocast(**amp):
        o = model(x)
        loss = F.cross_entropy(o['mu_cau'].float(), y)                       # L_cau
        logs['cau'] = loss.item()
        if causal:
            logp_con = F.log_softmax(o['mu_con'].float(), 1)                  # KL(U || softmax(mu_con))
            u = torch.full_like(logp_con, 1.0 / logp_con.shape[1])
            l_con = F.kl_div(logp_con, u, reduction='batchmean')
            loss = loss + a.lambda_con * l_con; logs['con'] = l_con.item()
            if len(bank) >= a.bs_lab and a.lambda_b > 0:
                z = bank.sample(y, a.bank_mode).to(o['eta_cau'].dtype)
                l_b = F.cross_entropy(model.intervene(o['eta_cau'], z).float(), y)   # L_b
                loss = loss + a.lambda_b * l_b; logs['b'] = l_b.item()
            bank.push(o['eta_con'], y)
        if need_unl:
            uw, us = next(unl_it)
            uw = uw.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            us = us.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            ramp = math.exp(-5 * (1 - min(1.0, it / max(1, a.rampup * a.iters))) ** 2)
            if a.method == 'fixmatch':
                with torch.no_grad():
                    pw = torch.softmax(model(uw)['mu_cau'].float(), 1)
                conf, pl = pw.max(1)
                mask = (conf >= a.fm_threshold).float()
                l_u = (F.cross_entropy(model(us)['mu_cau'].float(), pl, reduction='none') * mask).mean()
                loss = loss + l_u; logs['u'] = l_u.item(); logs['mask'] = mask.mean().item()
            else:                                                             # Mean-Teacher consistency L_CR
                with torch.no_grad():
                    pt = torch.softmax(teacher(uw)['mu_cau'].float(), 1)
                ps = torch.softmax(model(us)['mu_cau'].float(), 1)
                l_cr = F.mse_loss(ps, pt)
                w = (a.lambda_cr if a.method == 'caustd' else 1.0) * ramp
                loss = loss + w * l_cr; logs['cr'] = l_cr.item()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step(); sched.step()
    if teacher is not None:
        ema_update()
    if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
        sc = val_score(model)
        hist.append(dict(it=it + 1, val_bacc=sc, **logs))
        if sc > best:
            best, best_it = sc, it + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'it {it+1:5d} loss {loss.item():.4f} {logs} val_bacc {sc:.4f} (best {best:.4f}@{best_it}) '
              f'{(time.time()-t0)/60:.1f} min', flush=True)

model.load_state_dict(best_state)
res = dict(run=run, method=a.method, tag=a.tag, dataset=a.dataset, fold=a.fold, seed=a.seed,
           protocol=a.protocol, args=vars(a), best_val_bacc=best, best_iter=best_it, history=hist,
           n=dict(labeled=len(lab_frame), unlabeled=len(S['unlabeled']), synthetic=len(syn_paths),
                  val=len(S['val']), test=len(S['test']), external=len(S['external'])),
           train_minutes=(time.time() - t0) / 60)

for role in ('test', 'external'):
    fr = S[role]
    if len(fr) == 0:
        continue
    p = E.predict(model, fr, cache, dev, workers=a.workers)
    w = E.cluster_weights(fr.global_cluster.values)
    res[role] = E.metrics(fr.label.values, p, w=w)             # primary: each duplicate cluster counts once
    res[role + '_img'] = E.metrics(fr.label.values, p)         # secondary: image-level
    pd.DataFrame(dict(path=fr.path.values, dataset=fr.dataset.values, cluster=fr.global_cluster.values,
                      label=fr.label.values, prob=p)).to_csv(
        os.path.join(rdir, f'predictions_{role}.csv'), index=False)
    if role == 'test' and not a.skip_extras:
        res['perturb'] = {}
        yhat = (p >= 0.5).astype(int)
        for name in E.PERTURBATIONS:
            pp = E.predict(model, fr, cache, dev, perturb=name, workers=a.workers)
            m = E.metrics(fr.label.values, pp, w=w)
            m['flip_rate'] = float(np.average((pp >= 0.5).astype(int) != yhat, weights=w))
            res['perturb'][name] = m

if causal and not a.skip_extras:
    tr = pd.concat([S['labeled'], S['unlabeled']])
    _, fc_tr, fn_tr = E.predict(model, tr, cache, dev, workers=a.workers, return_feats=True)
    _, fc_te, fn_te = E.predict(model, S['test'], cache, dev, workers=a.workers, return_feats=True)
    res['probe'] = dict(f_cau_auc=E.probe_auc(fc_tr, tr.label.values, fc_te, S['test'].label.values),
                        f_con_auc=E.probe_auc(fn_tr, tr.label.values, fn_te, S['test'].label.values))

if a.extra_tests:
    E.set_harmonize_reference(S['train_all'], cache)              # training images only
    fr = S['test']; w = E.cluster_weights(fr.global_cluster.values)
    p0 = E.predict(model, fr, cache, dev, workers=a.workers)
    ph = E.predict(model, fr, cache, dev, perturb='harmonize', workers=a.workers)
    m = E.metrics(fr.label.values, ph, w=w)
    m['flip_rate'] = float(np.average((ph >= 0.5) != (p0 >= 0.5), weights=w))
    res['counterfactual_harmonize'] = m
    if len(S['external']):
        fe = S['external']; we = E.cluster_weights(fe.global_cluster.values)
        res['counterfactual_harmonize_external'] = E.metrics(fe.label.values, E.predict(model, fe, cache, dev, perturb='harmonize', workers=a.workers), w=we)
    tr = pd.concat([S['labeled'], S['unlabeled']])
    _, fc_tr, fn_tr = E.predict(model, tr, cache, dev, workers=a.workers, return_feats=True)
    _, fc_te, fn_te = E.predict(model, S['test'], cache, dev, workers=a.workers, return_feats=True)
    at_tr, at_te = E.acquisition_attributes(tr, cache), E.acquisition_attributes(S['test'], cache)
    acq = {}
    for att in at_tr:
        acq[f'{att}_f_cau_auc'] = E.probe_auc(fc_tr, at_tr[att], fc_te, at_te[att])
        if fn_tr is not None:
            acq[f'{att}_f_con_auc'] = E.probe_auc(fn_tr, at_tr[att], fn_te, at_te[att])
    res['acq_probe'] = acq
if a.save_model:
    torch.save(model.state_dict(), os.path.join(rdir, 'model.pt'))

save_json(res, os.path.join(rdir, 'result.json'))
print('TEST', res.get('test'), '\nEXTERNAL', res.get('external'), '\nPROBE', res.get('probe'))
