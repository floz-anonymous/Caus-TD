#!/usr/bin/env bash
# Example: run one job list on the GPUs Slurm assigns, K jobs per GPU, then aggregate.
#   python scripts/05_make_jobs.py --config configs/data.yaml --out runs/jobs_all.txt
#   JOBS=runs/jobs_all.txt sbatch slurm/run_jobs.sbatch
# Finished runs are skipped, so an interrupted list can be resubmitted unchanged.
#SBATCH --job-name=caustd
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:<gpu type>:<number of GPUs>
#SBATCH --cpus-per-task=<16 x number of GPUs>
#SBATCH --mem=<100G x number of GPUs>
#SBATCH --time=<time limit>
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source <path-to-venv>/bin/activate
export CAUSTD_DATA=<datasets folder> CAUSTD_OUT=<output folder>
nvidia-smi -L; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python scripts/gpu_pool.py "${JOBS:?set JOBS=<job list>}" --per-gpu "${PER_GPU:-5}" --logdir "$CAUSTD_OUT/logs"
python scripts/06_aggregate.py --config configs/data.yaml
