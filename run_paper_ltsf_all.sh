#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# Example:
#   GPU_IDS="0 1" GPU_SLOTS=2 DATASETS="ETTh1 ETTh2 ETTm1 ETTm2 weather electricity" ./run_paper_ltsf_all.sh
DATASETS="${DATASETS:-ETTh1 ETTh2 ETTm1 ETTm2 weather electricity}"
GPU_IDS="${GPU_IDS:-0}"
GPU_SLOTS="${GPU_SLOTS:-1}"
MAX_PARALLEL_PER_DATASET="${MAX_PARALLEL_PER_DATASET:-1}"

echo "Paper LTSF run"
echo "  datasets=$DATASETS"
echo "  gpu_ids=$GPU_IDS"
echo "  gpu_slots=$GPU_SLOTS"
echo "  max_parallel_per_dataset=$MAX_PARALLEL_PER_DATASET"
echo ""

for dataset in $DATASETS; do
  config="configs_paper/${dataset}.conf"
  if [ ! -f "$config" ]; then
    echo "Missing config: $config"
    continue
  fi
  (
    GPU_IDS="$GPU_IDS" \
    GPU_SLOTS="$GPU_SLOTS" \
    MAX_PARALLEL="$MAX_PARALLEL_PER_DATASET" \
    tools/run_dataset_queue.sh "$config"
  ) &
  echo "launched $dataset"
done

wait
echo "ALL PAPER LTSF DATASETS DONE"
