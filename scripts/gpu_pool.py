#!/usr/bin/env python3
"""Run a job list on N GPUs with K concurrent jobs per GPU, honouring 'required file' dependencies.
Job list: one job per line, REQUIRED_FILE<TAB>COMMAND; a job starts once REQUIRED_FILE exists ('-' = none).

    python scripts/gpu_pool.py runs/jobs_all.txt --per-gpu 5            # GPUs from CUDA_VISIBLE_DEVICES
    python scripts/gpu_pool.py runs/jobs_all.txt --gpus 0 1 --per-gpu 5
    python scripts/gpu_pool.py runs/jobs_all.txt --cpu --per-gpu 4      # no GPU

Exits with status 1 if any job still fails after the retries (list in <logdir>/failed.txt)."""
import argparse, hashlib, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('jobfile')
ap.add_argument('--gpus', nargs='+', default=None, help='GPU ids (default: all visible)')
ap.add_argument('--per-gpu', type=int, default=5)
ap.add_argument('--logdir', default='logs')
ap.add_argument('--retries', type=int, default=1)
ap.add_argument('--cpu', action='store_true', help='run on the CPU only (hides all GPUs from the jobs)')
a = ap.parse_args()

if a.cpu:
    a.gpus = ['']
elif a.gpus is None:
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis:                                   # respect the GPUs assigned by your scheduler / environment
        a.gpus = vis.split(',')
    else:
        try:
            out = subprocess.check_output(['nvidia-smi', '-L'], text=True)
            a.gpus = [str(i) for i in range(len(out.strip().splitlines()))]
        except Exception:
            a.gpus = ['']                     # CPU
os.makedirs(a.logdir, exist_ok=True)
pending = []
for line in open(a.jobfile):
    line = line.rstrip('\n')
    if line.strip():
        req, cmd = line.split('\t', 1)
        pending.append(dict(req=req, cmd=cmd, tries=0))
slots = {(g, k): None for g in a.gpus for k in range(a.per_gpu)}
done, failed = 0, []
t0 = time.time()
last = 0
print(f'{len(pending)} jobs on GPUs {a.gpus} x {a.per_gpu}', flush=True)


def ready(j):
    return j['req'] == '-' or os.path.exists(os.path.expandvars(os.path.expanduser(j['req'])))


while pending or any(slots.values()):
    for key, run in slots.items():
        if run is not None and run['p'].poll() is not None:
            j = run['job']
            if run['p'].returncode == 0:
                done += 1
            elif j['tries'] < a.retries:
                j['tries'] += 1; pending.append(j)
            else:
                failed.append(j)
                print(f'[FAILED] {j["cmd"]}  (log {run["log"]})', flush=True)
            slots[key] = None
    for key in slots:
        if slots[key] is None:
            idx = next((i for i, j in enumerate(pending) if ready(j)), None)
            if idx is None:
                break
            j = pending.pop(idx)
            h = hashlib.md5(j['cmd'].encode()).hexdigest()[:10]
            log = os.path.join(a.logdir, f'{h}.log')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=key[0], OMP_NUM_THREADS='2')
            with open(log, 'a') as lf:
                lf.write(f'\n### {time.ctime()}  {j["cmd"]}\n'); lf.flush()
                p = subprocess.Popen(j['cmd'], shell=True, env=env, stdout=lf, stderr=subprocess.STDOUT)
            slots[key] = dict(p=p, job=j, log=log)
    running = sum(v is not None for v in slots.values())
    if pending and running == 0 and not any(ready(j) for j in pending):
        print('[STOP] remaining jobs wait for files that will never appear:', flush=True)
        for j in pending:
            print('   needs', j['req'], '->', j['cmd'][:120])
        break
    if time.time() - last >= 60:
        print(f'{time.strftime("%H:%M:%S")} done {done} running {running} pending {len(pending)} '
              f'failed {len(failed)}  elapsed {(time.time()-t0)/3600:.2f} h', flush=True)
        last = time.time()
    time.sleep(5)
print(f'\nfinished: {done} ok, {len(failed)} failed')
with open(os.path.join(a.logdir, 'failed.txt'), 'w') as f:
    f.write('\n'.join(j['cmd'] for j in failed))
sys.exit(1 if failed or pending else 0)
