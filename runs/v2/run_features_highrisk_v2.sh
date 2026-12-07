#!/bin/bash
# Env overrides: PY (python interpreter), GPU_OFFSET (first GPU index, default 3),
# BATCH_SIZE (default 4).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv312/bin/python}"
GPU_OFFSET="${GPU_OFFSET:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
for i in 0 1 2 3; do
  gpu=$((i+GPU_OFFSET))
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -I eval/features.py \
    --goldens "runs/v2/highrisk_gold_shards/shard_${i}.jsonl" \
    --out "runs/v2/features_highrisk_v2_shard${i}.npz" \
    --task highrisk --device cuda --batch-size "$BATCH_SIZE" \
    > "runs/v2/features_highrisk_v2_shard${i}.log" 2>&1 &
done
wait
echo "all shards done"
