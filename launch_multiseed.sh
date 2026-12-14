#!/usr/bin/env bash
# 多种子实验：seed 2025 + 2026，Clean/Easy/Hard 三条件，分摊到 3 张卡。
set -u

REPO=/home/lbh/GAST-PF
PY=/home/lbh/.conda/envs/DeMo/bin/python
cd "$REPO" || exit 1

export LD_LIBRARY_PATH="/home/lbh/.conda/envs/DeMo/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

run_one() {
    local seed="$1" cond="$2" gpu="$3"
    local root="$REPO/outputs/formal_gast_seed${seed}_multigpu/$cond"
    local logdir="$REPO/outputs/formal_gast_seed${seed}_multigpu/launcher_logs"
    mkdir -p "$root" "$logdir"
    local log="$logdir/${cond}_gpu${gpu}.log"
    echo "[$(date -Is)] START seed=$seed cond=$cond gpu=$gpu" >> "$log"
    "$PY" -u scripts/训练与评估/run_trajimpute_experiments.py \
        --protocol "$cond" \
        --variant GAST \
        --seed "$seed" \
        --gpu "$gpu" \
        --batch-size 64 \
        --num-workers 4 \
        --epochs 100 \
        --max-train-retries 6 \
        --output-root "$root" \
        >> "$log" 2>&1
    local rc=$?
    echo "[$(date -Is)] END seed=$seed cond=$cond gpu=$gpu rc=$rc" >> "$log"
    return $rc
}

(
  run_one 2025 clean 0
  run_one 2026 clean 0
) &
p0=$!
(
  run_one 2025 easy 1
  run_one 2026 easy 1
) &
p1=$!
(
  run_one 2025 hard 2
  run_one 2026 hard 2
) &
p2=$!

echo "launched: gpu0=$p0 gpu1=$p1 gpu2=$p2"
wait
echo "[$(date -Is)] ALL DONE"
