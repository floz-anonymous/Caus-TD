#!/usr/bin/env bash
# Example: duplicate audit, cluster-level folds and image cache (CPU only).
# Replace every <...> with the values of your cluster, then: sbatch slurm/build_manifest.sbatch
#SBATCH --job-name=caustd-manifest
#SBATCH --partition=<partition>
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source <path-to-venv>/bin/activate
export CAUSTD_DATA=<datasets folder> CAUSTD_OUT=<output folder>
python scripts/00_extract_ovus.py
python scripts/01_build_manifest.py --config configs/data.yaml
python scripts/export_splits.py --config configs/data.yaml --out results/splits
