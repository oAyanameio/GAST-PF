#!/usr/bin/env bash
# Clean 条件并行加速：
#   GPU0: seed2025 clean UNIV -> ZARA1 -> ZARA2
#   GPU1: seed2026 clean ETH  -> ZARA1
#   GPU2: seed2026 clean HOTEL -> UNIV -> ZARA2
# 已完成 scene 自动跳过；未完成从 last.ckpt 续训。
set -u
REPO=/home/lbh/GAST-PF
PY=/home/lbh/.conda/envs/DeMo/bin/python
cd "$REPO" || exit 1
export LD_LIBRARY_PATH="/home/lbh/.conda/envs/DeMo/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
LOGDIR="$REPO/outputs/multiseed_parallel_logs"
mkdir -p "$LOGDIR"

run_one() {
  local seed="$1" scene="$2" gpu="$3"
  local root="$REPO/outputs/formal_gast_seed${seed}_multigpu/clean"
  local run_dir="$root/GAST_${scene}_clean_seed${seed}_uni"
  if compgen -G "$run_dir/eval/*/*/results.json" >/dev/null 2>&1; then
    echo "[$(date -Is)] SKIP clean seed=$seed $scene" >> "$LOGDIR/skipped.log"
    return 0
  fi
  local log="$LOGDIR/clean_${seed}_${scene}_gpu${gpu}.log"
  echo "[$(date -Is)] START clean seed=$seed $scene gpu=$gpu" | tee -a "$log"
  "$PY" -u scripts/训练与评估/run_trajimpute_experiments.py \
      --protocol clean --variant GAST --seed "$seed" \
      --scenes "$scene" --gpu "$gpu" \
      --batch-size 64 --num-workers 4 --epochs 100 --max-train-retries 6 \
      --output-root "$root" --allow-scene-partition \
      >> "$log" 2>&1
  local rc=$?
  echo "[$(date -Is)] END clean seed=$seed $scene gpu=$gpu rc=$rc" | tee -a "$log"
  return $rc
}

(
  for s in UNIV ZARA1 ZARA2; do run_one 2025 "$s" 0; done
) > "$LOGDIR/clean_lane_gpu0.out" 2>&1 & p0=$!

(
  for s in ETH ZARA1; do run_one 2026 "$s" 1; done
) > "$LOGDIR/clean_lane_gpu1.out" 2>&1 & p1=$!

(
  for s in HOTEL UNIV ZARA2; do run_one 2026 "$s" 2; done
) > "$LOGDIR/clean_lane_gpu2.out" 2>&1 & p2=$!

echo "launched clean lanes: gpu0=$p0 gpu1=$p1 gpu2=$p2"
wait
echo "[$(date -Is)] CLEAN ALL DONE"
