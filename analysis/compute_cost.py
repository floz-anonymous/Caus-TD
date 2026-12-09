"""Compute analysis: parameters, inference latency on one H200 (batch 1 and 64, bf16 autocast,
50 warm-up + 200 timed passes, CUDA-synchronised), ADiS parameters / training / sampling cost, training time per run."""
import sys, os, json, glob, time, re, torch, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from caustd.models.cats import CaTSNet
from caustd.models.adis import ADiSNet, Diffusion
out_dir, res_dirs = sys.argv[1], sys.argv[2:]
dev = torch.device('cuda'); torch.backends.cudnn.benchmark = True
def count(m): return sum(p.numel() for p in m.parameters()) / 1e6, sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6
@torch.no_grad()
def latency(fn, x, n=200, warm=50):
    for _ in range(warm): fn(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn(x)
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000
rows = []
for name, causal in (('Caus-TD (CaTS, causal)', True), ('Supervised / MT / FixMatch backbone+head', False)):
    m = CaTSNet(causal=causal, pretrained=False).to(dev).eval().to(memory_format=torch.channels_last)
    tot, tr = count(m)
    def f(x):
        with torch.autocast('cuda', dtype=torch.bfloat16): return m(x)
    r = dict(model=name, params_total_M=round(tot, 2), params_trainable_M=round(tr, 2))
    for b in (1, 64):
        x = torch.randn(b, 3, 256, 256, device=dev).to(memory_format=torch.channels_last)
        ms = latency(f, x); r[f'ms_per_batch_bs{b}'] = round(ms, 2); r[f'ms_per_image_bs{b}'] = round(ms / b, 3)
    rows.append(r)
a = ADiSNet(1, 128, 4, 3).to(dev).eval(); diff = Diffusion(device=dev)
tot, _ = count(a); lo = torch.randn(128, 1, 64, 64, device=dev)
torch.cuda.synchronize(); t = time.perf_counter()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): diff.sample(a, lo, 128, 50)
torch.cuda.synchronize(); gen = (time.perf_counter() - t) / 128 * 1000
rows.append(dict(model='ADiS denoiser (J=3, r=4), DDIM 50 steps', params_total_M=round(tot, 2), params_trainable_M=round(tot, 2),
                 ms_per_image_bs128_generation=round(gen, 2)))
print(pd.DataFrame(rows).to_string(index=False))
# training cost from finished runs
tm = []
for d in res_dirs:
    for f in glob.glob(os.path.join(d, 'runs', '*', 'result.json')):
        r = json.load(open(f)); tm.append(dict(method=r['method'], tag=r['tag'], minutes=r['train_minutes']))
tm = pd.DataFrame(tm)
print('\ntraining minutes per run (3000 iters, up to 5 runs sharing one H200):')
print(tm[tm.tag == ''].groupby('method').minutes.describe()[['count', 'mean', 'std']].round(2).to_string())
ad = []
for d in res_dirs:
    for f in glob.glob(os.path.join(d, 'adis', '*', 'stats.json')):
        ad.append(dict(run=os.path.basename(os.path.dirname(f)), n_train=json.load(open(f))['n_train'], n_kept=json.load(open(f))['n_kept']))
print('\nADiS runs:', len(ad))
json.dump(dict(models=rows, train_minutes=tm.groupby('method').minutes.mean().round(2).to_dict()), open(os.path.join(out_dir, 'compute_cost.json'), 'w'), indent=1)
