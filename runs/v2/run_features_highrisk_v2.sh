#!/bin/bash
set -euo pipefail
cd /home/zhuwei6/risk-jev
PY=/home/zhuwei6/risk-jev/.venv312/bin/python
for i in 0 1 2 3; do
  gpu=$((i+3))
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -I eval/features.py \
    --goldens "runs/v2/highrisk_gold_shards/shard_${i}.jsonl" \
    --out "runs/v2/features_highrisk_v2_shard${i}.npz" \
    --task highrisk --device cuda --batch-size 4 \
    > "runs/v2/features_highrisk_v2_shard${i}.log" 2>&1 &
done
wait
echo "all shards done"
