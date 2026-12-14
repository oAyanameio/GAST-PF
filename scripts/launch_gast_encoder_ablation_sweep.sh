#!/usr/bin/env bash
set -euo pipefail
REPO=/home/lbh/GAST-PF
PY=/home/lbh/.conda/envs/DeMo/bin/python
cd "$REPO"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export LD_LIBRARY_PATH="/home/lbh/.conda/envs/DeMo/lib:${LD_LIBRARY_PATH:-}"
mkdir -p outputs/gast_encoder_ablations_20261213/logs
exec "$PY" -u scripts/run_gast_encoder_ablation_sweep.py \
  > outputs/gast_encoder_ablations_20261213/logs/scheduler.log 2>&1
