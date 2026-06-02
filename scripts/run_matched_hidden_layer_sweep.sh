#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_afflora_input_0p6b.yaml}"
GPU_LIST=(${GPU_LIST:-5 6 7})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
LAYERS=(${LAYERS:-0 3 6 9 12 18 21 27})
SEEDS=(${SEEDS:-42 43 44})
RANK="${RANK:-13}"
ALPHA="${ALPHA:-26}"
LOG_DIR="$EXP_ROOT/logs/matched_hidden_layer_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs_retrieval" "$EXP_ROOT/docs"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/runner.log"
}

has_metrics() {
  local pattern="$1"
  local path
  for path in $EXP_ROOT/outputs_retrieval/$pattern; do
    [[ -f "$path/metrics.json" ]] && return 0
  done
  return 1
}

run_layer_job() {
  local gpu="$1"
  local layer="$2"
  local seed="$3"
  local tag="matched_layer${layer}_lora_r${RANK}_seed${seed}"
  local out_dir="$EXP_ROOT/outputs_retrieval/$(date +%Y%m%d_%H%M%S)_${tag}"
  local targets="layers.${layer}.self_attn.q_proj,layers.${layer}.self_attn.k_proj,layers.${layer}.self_attn.v_proj,layers.${layer}.self_attn.o_proj"
  log "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/scripts/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant hidden_lora \
    --output-dir "$out_dir" \
    --lora-rank "$RANK" \
    --lora-alpha "$ALPHA" \
    --lora-target-modules "$targets" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log "DONE gpu=$gpu tag=$tag"
}

declare -a JOBS=()
for layer in "${LAYERS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    if has_metrics "*_matched_layer${layer}_lora_r${RANK}_seed${seed}"; then
      log "SKIP existing layer=$layer rank=$RANK seed=$seed"
    else
      JOBS+=("${layer}|${seed}")
    fi
  done
done

log "matched hidden layer sweep jobs=${#JOBS[@]} layers=${LAYERS[*]} seeds=${SEEDS[*]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "$LOG_DIR/nvidia_smi_start.log" >/dev/null
fi

running=0
gpu_idx=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r layer seed <<< "$job"
  gpu="${GPU_LIST[$gpu_idx]}"
  gpu_idx=$(((gpu_idx + 1) % ${#GPU_LIST[@]}))
  run_layer_job "$gpu" "$layer" "$seed" &
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait -n
    running=$((running - 1))
  fi
done

wait
"$PY" "$EXP_ROOT/scripts/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log "matched hidden layer sweep finished"
