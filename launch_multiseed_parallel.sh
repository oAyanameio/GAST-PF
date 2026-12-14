#!/usr/bin/env bash
# 多种子并行加速：每个场景一个独立 runner 调用，跨 3 卡分配。
# 已完成场景自动跳过（检测 eval/results.json）；未完成的从 last.ckpt 续训。
set -u

REPO=/home/lbh/GAST-PF
PY=/home/lbh/.conda/envs/DeMo/bin/python
cd "$REPO" || exit 1

export LD_LIBRARY_PATH="/home/lbh/.conda/envs/DeMo/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

SCENES="ETH HOTEL UNIV ZARA1 ZARA2"
LOGDIR="$REPO/outputs/multiseed_parallel_logs"
mkdir -p "$LOGDIR"

# run_one <seed> <cond> <scene> <gpu>
run_one() {
  local seed="$1" cond="$2" scene="$3" gpu="$4"
  local root="$REPO/outputs/formal_gast_seed${seed}_multigpu/$cond"
  local run_dir="$root/GAST_${scene}_${cond}_seed${seed}_uni"
  # 已完成则跳过
  if compgen -G "$run_dir/eval/*/*/results.json" > /dev/null 2>&1; then
    echo "[$(date -Is)] SKIP done seed=$seed $cond/$scene" | tee -a "$LOGDIR/skipped.log"
    return 0
  fi
  local log="$LOGDIR/${seed}_${cond}_${scene}_gpu${gpu}.log"
  echo "[$(date -Is)] START seed=$seed $cond/$scene gpu=$gpu" | tee -a "$log"
  "$PY" -u scripts/训练与评估/run_trajimpute_experiments.py \
      --protocol "$cond" --variant GAST --seed "$seed" \
      --scenes "$scene" --gpu "$gpu" \
      --batch-size 64 --num-workers 4 --epochs 100 --max-train-retries 6 \
      --output-root "$root" \
      --allow-scene-partition \
      >> "$log" 2>&1
  local rc=$?
  echo "[$(date -Is)] END seed=$seed $cond/$scene gpu=$gpu rc=$rc" | tee -a "$log"
}

# ---- 队列定义：每个 GPU 一个串行子脚本 ----
# GPU0: clean 全部（ETH 续训 + 其余 4）
# GPU1: easy 剩余（HOTEL 续训 + UNIV/ZARA1/ZARA2）
# GPU2: hard 剩余（HOTEL 续训 + UNIV/ZARA1/ZARA2）

(
  for s in $SCENES; do run_one 2025 clean "$s" 0; done
  for s in $SCENES; do run_one 2026 clean "$s" 0; done
) > "$LOGDIR/lane_gpu0.out" 2>&1 & p0=$!

(
  for s in HOTEL UNIV ZARA1 ZARA2; do run_one 2025 easy "$s" 1; done
  for s in $SCENES; do run_one 2026 easy "$s" 1; done
) > "$LOGDIR/lane_gpu1.out" 2>&1 & p1=$!

(
  for s in HOTEL UNIV ZARA1 ZARA2; do run_one 2025 hard "$s" 2; done
  for s in $SCENES; do run_one 2026 hard "$s" 2; done
) > "$LOGDIR/lane_gpu2.out" 2>&1 & p2=$!

echo "launched lanes: gpu0=$p0 gpu1=$p1 gpu2=$p2"
wait
echo "[$(date -Is)] ALL DONE"
