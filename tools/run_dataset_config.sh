#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${1:?Usage: tools/run_dataset_config.sh configs/ETTh1.conf}"
GPU_IDS_OVERRIDE="${GPU_IDS:-}"
MAX_PARALLEL_OVERRIDE="${MAX_PARALLEL:-}"
source "$CONFIG_PATH"

PY="${PY:-python}"
RESULT_DIR="${RESULT_DIR:-pdunet_results}"
DATA_ALIAS="${DATA_ALIAS:-$DATA}"
SEQ_LEN="${SEQ_LEN:-96}"
LABEL_LEN="${LABEL_LEN:-48}"
DMODEL_C="${DMODEL_C:-$ENC_IN}"
PATCH_LIST=("${PATCH_LIST[@]:-8}")
STRIDE_LIST=("${STRIDE_LIST[@]:-4}")
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
STRUCT="${STRUCT:-1}"
STAGE_GRAD="${STAGE_GRAD:-1}"
if [ -n "$GPU_IDS_OVERRIDE" ]; then
  # Command-line override, e.g. GPU_IDS="0 1 2 3" MAX_PARALLEL=4 ./run_ETTh1.sh
  read -r -a GPU_IDS <<< "$GPU_IDS_OVERRIDE"
fi
if [ -n "$MAX_PARALLEL_OVERRIDE" ]; then
  MAX_PARALLEL="$MAX_PARALLEL_OVERRIDE"
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_IDS[@]}}"

mkdir -p "$RESULT_DIR/tmp"
RESULT_FILE="$RESULT_DIR/${DATA_ALIAS}_results.txt"
LOCK_DIR="$RESULT_FILE.lock"
HOST_TAG="$(hostname | tr '/: ' '___')"
GPU_LOCK_ROOT="$RESULT_DIR/locks/$HOST_TAG"
mkdir -p "$GPU_LOCK_ROOT"

if [ ! -f "$RESULT_FILE" ]; then
  {
    echo "PDUNet results for $DATA_ALIAS"
    echo "Config file: $CONFIG_PATH"
    echo "Created at : $(date '+%F %T')"
    echo ""
  } > "$RESULT_FILE"
fi

running_jobs() {
  jobs -pr | wc -l | tr -d ' '
}

append_locked() {
  local block_file="$1"
  while ! mkdir "$LOCK_DIR" 2>/dev/null; do
    sleep 0.2
  done
  cat "$block_file" >> "$RESULT_FILE"
  rmdir "$LOCK_DIR"
}

acquire_gpu() {
  local gpu lock_dir
  ACQUIRED_GPU=""
  while true; do
    for gpu in "${GPU_IDS[@]}"; do
      lock_dir="$GPU_LOCK_ROOT/gpu_${gpu}.lock"
      if [ -d "$lock_dir" ] && [ -f "$lock_dir/info.txt" ]; then
        old_pid="$(grep '^pid=' "$lock_dir/info.txt" 2>/dev/null | head -1 | cut -d= -f2 || true)"
        if [ -n "$old_pid" ] && ! kill -0 "$old_pid" 2>/dev/null; then
          rm -rf "$lock_dir"
        fi
      fi
      if mkdir "$lock_dir" 2>/dev/null; then
        {
          echo "pid=$BASHPID"
          echo "dataset=$DATA_ALIAS"
          echo "time=$(date '+%F %T')"
        } > "$lock_dir/info.txt"
        ACQUIRED_GPU="$gpu"
        return 0
      fi
    done
    sleep 10
  done
}

release_gpu() {
  local gpu="$1"
  if [ -n "$gpu" ]; then
    rm -rf "$GPU_LOCK_ROOT/gpu_${gpu}.lock"
  fi
}

run_one() {
  local pred="$1"
  local k="$2"
  local r="$3"
  local sw="$4"
  local lr="$5"
  local bs="$6"
  local seed="$7"
  local d_model="$8"
  local d_ff="$9"
  local patch_len="${10}"
  local stride="${11}"

  local run_name="${DATA_ALIAS}_pl${pred}_k${k}_r${r}_sw${sw}_lr${lr}_bs${bs}_dm${d_model}_dff${d_ff}_pa${patch_len}_st${stride}_seed${seed}"
  local started_at ended_at status code
  local gpu effective_struct effective_stage_grad
  local log_file block_file
  log_file="$(mktemp "$RESULT_DIR/tmp/${run_name}.XXXXXX.log")"
  block_file="$(mktemp "$RESULT_DIR/tmp/${run_name}.XXXXXX.txt")"
  started_at="$(date '+%F %T')"
  acquire_gpu
  gpu="$ACQUIRED_GPU"
  trap 'release_gpu "$gpu"' EXIT

  effective_struct="$STRUCT"
  effective_stage_grad="$STAGE_GRAD"
  if [ "$sw" = "0" ] || [ "$sw" = "0.0" ] || [ "$sw" = "0.00" ]; then
    effective_struct=0
    effective_stage_grad=0
  fi

  set +e
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_longExp.py \
    --random_seed "$seed" \
    --is_training 1 \
    --model_id "${DATA_ALIAS}_96_${pred}" \
    --model PDUNet \
    --data "$DATA" \
    --root_path ./data \
    --data_path "$DATA_PATH" \
    --features M \
    --seq_len "$SEQ_LEN" \
    --label_len "$LABEL_LEN" \
    --pred_len "$pred" \
    --enc_in "$ENC_IN" \
    --d_model_c "$DMODEL_C" \
    --r "$r" \
    --k "$k" \
    --d_model "$d_model" \
    --d_ff "$d_ff" \
    --patch_len "$patch_len" \
    --stride "$stride" \
    --stage_loss_weight "$sw" \
    --use_struct_loss "$effective_struct" \
    --use_stage_grad "$effective_stage_grad" \
    --train_epochs "$EPOCHS" \
    --patience "$PATIENCE" \
    --batch_size "$bs" \
    --learning_rate "$lr" \
    --itr 1 \
    --des "$run_name" > "$log_file" 2>&1
  code=$?
  set -e

  ended_at="$(date '+%F %T')"
  if [ "$code" -eq 0 ]; then
    status="DONE"
  else
    status="FAILED(exit=$code)"
  fi

  "$PY" tools/format_pdunet_result.py \
    --log "$log_file" \
    --status "$status" \
    --run_name "$run_name" \
    --dataset "$DATA_ALIAS" \
    --data_path "$DATA_PATH" \
    --pred_len "$pred" \
    --k "$k" \
    --r "$r" \
    --sw "$sw" \
    --lr "$lr" \
    --bs "$bs" \
    --seed "$seed" \
    --gpu "$gpu" \
    --d_model "$d_model" \
    --d_ff "$d_ff" \
    --patch_len "$patch_len" \
    --stride "$stride" \
    --struct "$effective_struct" \
    --stage_grad "$effective_stage_grad" \
    --started_at "$started_at" \
    --ended_at "$ended_at" > "$block_file"

  append_locked "$block_file"
  rm -f "$log_file" "$block_file"
  release_gpu "$gpu"
  trap - EXIT
}

job_idx=0
for pred in "${PRED_LIST[@]}"; do
  for k in "${K_LIST[@]}"; do
    for r in "${R_LIST[@]}"; do
      for sw in "${SW_LIST[@]}"; do
        for lr in "${LR_LIST[@]}"; do
          for bs in "${BS_LIST[@]}"; do
            for seed in "${SEED_LIST[@]}"; do
              for d_model in "${DMODEL_LIST[@]}"; do
                for d_ff in "${DFF_LIST[@]}"; do
                  for patch_len in "${PATCH_LIST[@]}"; do
                    for stride in "${STRIDE_LIST[@]}"; do
                      while [ "$(running_jobs)" -ge "$MAX_PARALLEL" ]; do
                        sleep 5
                      done
                      run_one "$pred" "$k" "$r" "$sw" "$lr" "$bs" "$seed" "$d_model" "$d_ff" "$patch_len" "$stride" &
                      job_idx=$((job_idx + 1))
                    done
                  done
                done
              done
            done
          done
        done
      done
    done
  done
done

wait
echo "ALL DONE: $DATA_ALIAS, jobs=$job_idx, result=$RESULT_FILE"
