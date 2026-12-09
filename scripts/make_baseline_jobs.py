"""Job list for re-implemented baselines: 5 folds x 3 seeds x 2 datasets (within) + 3 seeds x 2 (cross)."""
import sys
methods, out = sys.argv[1].split(','), sys.argv[2]
cfg = sys.argv[3] if len(sys.argv) > 3 else 'configs/data.yaml'
J = []
for m in methods:
    for ds in ('PCOS-US', 'PCOSGen'):
        for k in range(5):
            for s in (0, 1, 2):
                J.append(f'-\tpython scripts/07_train_baseline.py --config {cfg} --method {m} --dataset {ds} --fold {k} --seed {s} --workers 2')
        for s in (0, 1, 2):
            J.append(f'-\tpython scripts/07_train_baseline.py --config {cfg} --method {m} --dataset {ds} --fold -1 --seed {s} --protocol cross --workers 2')
open(out, 'w').write('\n'.join(J) + '\n'); print(len(J), 'jobs ->', out)
