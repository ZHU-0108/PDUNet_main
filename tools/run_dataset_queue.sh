#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${1:?Usage: tools/run_dataset_queue.sh configs/ETTh1.conf}"
GPU_IDS_OVERRIDE="${GPU_IDS:-}"
MAX_PARALLEL_OVERRIDE="${MAX_PARALLEL:-}"
source "$CONFIG_PATH"

PY="${PY:-python}"
RESULT_DIR="${RESULT_DIR:-pdunet_results}"
DATA_ALIAS="${DATA_ALIAS:-$DATA}"
RUN_PREFIX="${RUN_PREFIX:-$DATA_ALIAS}"
MODEL_ID_ALIAS="${MODEL_ID_ALIAS:-$RUN_PREFIX}"
SEQ_LEN="${SEQ_LEN:-96}"
LABEL_LEN="${LABEL_LEN:-48}"
DMODEL_C="${DMODEL_C:-$ENC_IN}"
PATCH_LIST=("${PATCH_LIST[@]:-8}")
STRIDE_LIST=("${STRIDE_LIST[@]:-4}")
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
STRUCT="${STRUCT:-1}"
STAGE_GRAD="${STAGE_GRAD:-1}"
RETRIES="${RETRIES:-1}"
RESUME="${RESUME:-1}"
COOLDOWN_ON_FAIL="${COOLDOWN_ON_FAIL:-20}"
GPU_SLOTS="${GPU_SLOTS:-1}"
PRED_INNER="${PRED_INNER:-0}"

if [ -n "$GPU_IDS_OVERRIDE" ]; then
  read -r -a GPU_IDS <<< "$GPU_IDS_OVERRIDE"
fi
if [ -n "$MAX_PARALLEL_OVERRIDE" ]; then
  MAX_PARALLEL="$MAX_PARALLEL_OVERRIDE"
fi
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_IDS[@]}}"

mkdir -p "$RESULT_DIR/logs" "$RESULT_DIR/runs"
RESULT_FILE="$RESULT_DIR/${DATA_ALIAS}_results.txt"
SUMMARY_FILE="$RESULT_DIR/${DATA_ALIAS}_summary.tsv"
APPEND_LOCK="$RESULT_DIR/${DATA_ALIAS}.append.lock"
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

if [ ! -f "$SUMMARY_FILE" ]; then
  printf "dataset\trun_name\tstatus\tattempt\tpred_len\tk\tr\tsw\tlr\tbs\tseed\tgpu\td_model\td_ff\tpatch_len\tstride\tmse\tmae\trse\tbest_val\ttest_at_best\tbest_epoch\tepochs_ran\tearly_stop\tparams_m\tavg_epoch_time_s\tsteps_per_epoch\ttrain_ms_per_iter\tlog\n" > "$SUMMARY_FILE"
fi

running_jobs() {
  jobs -pr | wc -l | tr -d ' '
}

append_locked() {
  local block_file="$1"
  local summary_file="$2"
  while ! mkdir "$APPEND_LOCK" 2>/dev/null; do
    sleep 0.2
  done
  cat "$block_file" >> "$RESULT_FILE"
  cat "$summary_file" >> "$SUMMARY_FILE"
  rmdir "$APPEND_LOCK"
}

acquire_gpu() {
  local gpu slot lock_dir old_pid
  ACQUIRED_GPU=""
  ACQUIRED_LOCK=""
  while true; do
    for gpu in "${GPU_IDS[@]}"; do
      for slot in $(seq 1 "$GPU_SLOTS"); do
        lock_dir="$GPU_LOCK_ROOT/gpu_${gpu}_slot_${slot}.lock"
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
            echo "gpu=$gpu"
            echo "slot=$slot"
            echo "time=$(date '+%F %T')"
          } > "$lock_dir/info.txt"
          ACQUIRED_GPU="$gpu"
          ACQUIRED_LOCK="$lock_dir"
          return 0
        fi
      done
    done
    sleep 5
  done
}

release_gpu() {
  local lock_dir="$1"
  if [ -n "$lock_dir" ]; then
    rm -rf "$lock_dir"
  fi
}

run_one_attempt() {
  local pred="$1" k="$2" r="$3" sw="$4" lr="$5" bs="$6" seed="$7" d_model="$8" d_ff="$9" patch_len="${10}" stride="${11}" attempt="${12}"
  local run_name="${RUN_PREFIX}_pl${pred}_k${k}_r${r}_sw${sw}_lr${lr}_bs${bs}_dm${d_model}_dff${d_ff}_pa${patch_len}_st${stride}_seed${seed}"
  local run_dir="$RESULT_DIR/runs/$DATA_ALIAS/$run_name"
  local log_file="$run_dir/attempt${attempt}.log"
  local block_file="$run_dir/attempt${attempt}.txt"
  local summary_file="$run_dir/attempt${attempt}.tsv"
  local done_file="$run_dir/done.ok"
  local gpu gpu_lock code status started_at ended_at effective_struct effective_stage_grad

  mkdir -p "$run_dir"
  if [ "$RESUME" = "1" ] && [ -f "$done_file" ]; then
    echo "SKIP done: $run_name"
    return 0
  fi

  acquire_gpu
  gpu="$ACQUIRED_GPU"
  gpu_lock="$ACQUIRED_LOCK"
  trap 'release_gpu "$gpu_lock"' RETURN
  started_at="$(date '+%F %T')"

  effective_struct="$STRUCT"
  effective_stage_grad="$STAGE_GRAD"
  if [ "$sw" = "0" ] || [ "$sw" = "0.0" ] || [ "$sw" = "0.00" ]; then
    effective_struct=0
    effective_stage_grad=0
  fi

  echo "START $run_name attempt=$attempt gpu=$gpu time=$started_at"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run_longExp.py \
    --random_seed "$seed" \
    --is_training 1 \
    --model_id "${MODEL_ID_ALIAS}_96_${pred}" \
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
  ended_at="$(date '+%F %T')"

  if [ "$code" -eq 0 ]; then
    status="DONE"
    touch "$done_file"
  else
    status="FAILED(exit=$code)"
    touch "$run_dir/failed.attempt${attempt}"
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

  "$PY" tools/extract_pdunet_summary.py \
    --log "$log_file" \
    --status "$status" \
    --run_name "$run_name" \
    --dataset "$DATA_ALIAS" \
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
    --attempt "$attempt" > "$summary_file"

  append_locked "$block_file" "$summary_file"
  release_gpu "$gpu_lock"
  trap - RETURN

  if [ "$code" -eq 0 ]; then
    echo "DONE  $run_name mse/mae in $summary_file"
    return 0
  fi
  echo "FAIL  $run_name attempt=$attempt log=$log_file"
  sleep "$COOLDOWN_ON_FAIL"
  return "$code"
}

run_one() {
  local pred="$1" k="$2" r="$3" sw="$4" lr="$5" bs="$6" seed="$7" d_model="$8" d_ff="$9" patch_len="${10}" stride="${11}"
  local attempt
  for attempt in $(seq 1 "$RETRIES"); do
    run_one_attempt "$pred" "$k" "$r" "$sw" "$lr" "$bs" "$seed" "$d_model" "$d_ff" "$patch_len" "$stride" "$attempt"
    if [ "$?" -eq 0 ]; then
      return 0
    fi
  done
  return 1
}

job_idx=0
launch_job() {
  while [ "$(running_jobs)" -ge "$MAX_PARALLEL" ]; do
    sleep 5
  done
  run_one "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" &
  job_idx=$((job_idx + 1))
}

if [ "$PRED_INNER" = "1" ]; then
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
                      for pred in "${PRED_LIST[@]}"; do
                        launch_job "$pred" "$k" "$r" "$sw" "$lr" "$bs" "$seed" "$d_model" "$d_ff" "$patch_len" "$stride"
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
else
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
                        launch_job "$pred" "$k" "$r" "$sw" "$lr" "$bs" "$seed" "$d_model" "$d_ff" "$patch_len" "$stride"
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
fi

wait
echo "ALL DONE: $DATA_ALIAS, jobs=$job_idx"
echo "Human log : $RESULT_FILE"
echo "Summary   : $SUMMARY_FILE"
