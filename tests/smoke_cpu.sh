#!/usr/bin/env bash
# End-to-end CPU smoke test on tiny fake data: no GPU, no real dataset, no pretrained classifier weights.
#
#   python tests/make_fake_data.py && bash tests/smoke_cpu.sh     # synthetic images in data/fake
#   bash tests/smoke_cpu.sh <folder with 260 or more .jpg files>   # fake layouts built from real images
#
# Stages: duplicate audit -> cluster-level folds -> ADiS (per fold) -> Caus-TD / Supervised / Mean Teacher /
# FixMatch with all ablation switches -> every literature baseline (one run each) -> the extra tests (probes and
# harmonisation) -> split export -> aggregation and statistics -> tables and figures from results/.
# Everything is written to a temporary folder. It checks that the pipeline runs, not what it learns.
# DiffMIC-v2 and AttrGuide load ImageNet / CLIP weights (downloaded once by torchvision / open_clip).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
T=$(mktemp -d)
if [ $# -ge 1 ]; then
    python tests/make_fake_data.py "$1" "$T/data"
    DATA="$T/data"
else
    [ -d data/fake/pcos_us ] || python tests/make_fake_data.py
    DATA="$(pwd)/data/fake"
fi
cat > "$T/cfg.yaml" <<YAML
root: $DATA
out_dir: $T/runs
datasets:
  PCOS-US: {type: folders, path: $DATA/pcos_us/data/train, classes: {infected: 1, notinfected: 0}}
  PCOSGen:
    type: table
    releases:
      - {images: $DATA/pcosgen_train/images, labels: $DATA/pcosgen_train/labels.xlsx}
      - {images: $DATA/pcosgen_test/images, labels: $DATA/pcosgen_test/labels.xlsx}
    name_col: imagePath
    positive: "Healthy == 0"
    negative: "Healthy == 1"
  OvUS-301: {type: folders, path: $DATA/ovus/extracted, classes: {PCO: 1, Dominant_Follicle: 0, Normal: 0}, external_only: true}
dedup: {tau: 6}
folds: 3
fold_seed: 2026
val_fraction: 0.2
labeled_fraction: 0.3
image_cache_size: 72
YAML
sed "s#^out_dir: .*#out_dir: $T/runs_extra#" "$T/cfg.yaml" > "$T/cfg_extra.yaml"
TINY="--iters 4 --eval-every 2 --bs-lab 4 --bs-unl 4 --no-pretrained"
CATS="$TINY --d-e 64 --n-layers 1"
ADIS="--epochs 1 --bs 8 --base 32 --out-size 32 --low-size 16 --steps 3 --ssim-min 0 --ssim-max 1"

echo "== 1. duplicate audit, clusters, folds"
python scripts/01_build_manifest.py --config "$T/cfg.yaml"

echo "== 2. main grid (ADiS per fold, four methods, ablations, loss weights, cross-dataset)"
python scripts/05_make_jobs.py --config "$T/cfg.yaml" --folds 3 --seeds 0 --workers 0 \
    --extra "$CATS" --adis-extra "$ADIS" --out "$T/jobs.txt"
python scripts/gpu_pool.py "$T/jobs.txt" --cpu --per-gpu "${SMOKE_PARALLEL:-4}" --logdir "$T/logs"

echo "== 3. literature baselines (one run each, fold 0, seed 0)"
# pre-training stages that do not scale with --iters are shortened through method options
declare -A SHORT=([diffaug]="--opt K=1 --opt n_per=2 --opt gen_steps=4 --opt gen_bs=2" \
                  [diffmicv2]="--opt dcg_iters=4" [cystnet]="--opt cae_iters=4")
for m in habit hdpan mcssal ssmt promptmatch camil capc caima stcem bankcausal diffaug diffmicv2 cystnet attrguide; do
    echo "-- $m"
    python scripts/07_train_baseline.py --config "$T/cfg.yaml" --method "$m" --dataset PCOSGen --fold 0 --seed 0 \
        --workers 0 $TINY ${SHORT[$m]:-} > "$T/logs/baseline_$m.log" 2>&1 || { tail -30 "$T/logs/baseline_$m.log"; exit 1; }
done

echo "== 4. extra tests (acquisition probes, harmonisation)"
python scripts/make_extra_jobs.py --config "$T/cfg.yaml" --extra-config "$T/cfg_extra.yaml" --out "$T/jobs_extra.txt" >/dev/null
python scripts/04_train_cats.py --config "$T/cfg_extra.yaml" --workers 0 --extra-tests --method caustd \
    --dataset PCOSGen --fold 0 --seed 0 $CATS > "$T/logs/extra.log" 2>&1 || { tail -30 "$T/logs/extra.log"; exit 1; }
python - "$T/runs_extra/runs/caustd__PCOSGen__fold0__s0/result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r.get('acq_probe') and r.get('counterfactual_harmonize'), 'extra tests missing from result.json'
print('acquisition probes:', {k: round(v, 3) for k, v in r['acq_probe'].items()})
PY

echo "== 5. split manifests"
python scripts/export_splits.py --config "$T/cfg.yaml" --out "$T/splits" | tail -1

echo "== 6. aggregation, statistics"
python scripts/06_aggregate.py --config "$T/cfg.yaml" --B 200 > "$T/logs/aggregate.log"
python - "$T/runs/results/all_runs.csv" <<'PY'
import pandas as pd, sys
R = pd.read_csv(sys.argv[1])
need = {'caustd', 'sup', 'mt', 'fixmatch', 'habit', 'hdpan', 'mcssal', 'ssmt', 'promptmatch', 'camil', 'capc', 'caima',
        'stcem', 'bankcausal', 'diffaug', 'diffmicv2', 'cystnet', 'attrguide'}
missing = need - set(R.method)
assert not missing, f'methods without a finished run: {missing}'
print(f'{len(R)} runs aggregated, all 18 methods present')
PY

echo "== 7. tables and figures of the paper from results/ (no GPU, no images)"
python analysis/tables.py --out "$T/tables.md" > /dev/null
for f in fig_shortcut fig_audit fig_external fig_probes fig_ablation fig_cross; do
    python analysis/figs/$f.py --out "$T/figures" > /dev/null
done
ls "$T/figures"/*.png | wc -l | xargs echo "figures written:"
echo "SMOKE TEST OK ($T)"
