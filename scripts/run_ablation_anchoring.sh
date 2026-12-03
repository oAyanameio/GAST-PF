#!/usr/bin/env bash
# GAST-no-anchoring 消融：5 场景 × 3 seed，GPU 2，后台运行。
set -u

cd /home/lbh/GAST-PF || exit 1

export PYTHONNOUSERSITE=1
export PYTHONPATH=.
PY=/home/lbh/.conda/envs/DeMo/bin/python
OUT=outputs/trajgap_ablation_anchoring
LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"

SCENES="ETH-M HOTEL-M UNIV-M ZARA1-M ZARA2-M"
SEEDS="2024 2025 2026"
GPU=2

echo "=== start $(date -Is) ===" | tee "$LOG_DIR/driver.log"
echo "variant=GAST-no-anchoring gpu=$GPU seeds=$SEEDS" | tee -a "$LOG_DIR/driver.log"

for SEED in $SEEDS; do
    RUN_DIR="$OUT/seed$SEED"
    if [ -f "$RUN_DIR/runs_GAST-no-anchoring_trajgap-bench_seed${SEED}.json" ]; then
        echo "[skip] seed $SEED already done" | tee -a "$LOG_DIR/driver.log"
        continue
    fi
    mkdir -p "$RUN_DIR"
    echo "=== seed $SEED begin $(date -Is) ===" | tee -a "$LOG_DIR/driver.log"
    "$PY" scripts/训练与评估/run_trajimpute_experiments.py \
        --protocol trajgap-bench \
        --variant GAST-no-anchoring \
        --scenes $SCENES \
        --seed "$SEED" \
        --gpu "$GPU" \
        --output-root "$RUN_DIR" \
        >> "$LOG_DIR/seed${SEED}.log" 2>&1
    RC=$?
    echo "=== seed $SEED end rc=$RC $(date -Is) ===" | tee -a "$LOG_DIR/driver.log"
    if [ $RC -ne 0 ]; then
        echo "[fail] seed $SEED rc=$RC, see $LOG_DIR/seed${SEED}.log" | tee -a "$LOG_DIR/driver.log"
        exit $RC
    fi
done

echo "=== all done $(date -Is) ===" | tee -a "$LOG_DIR/driver.log"
