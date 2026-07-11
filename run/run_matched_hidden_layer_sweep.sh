#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_0.6B.yaml}"
GPU_LIST=(${GPU_LIST:-5 6 7})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
LAYERS=(${LAYERS:-0 3 6 9 12 18 21 27})
SEEDS=(${SEEDS:-42 43 44})
RANK="${RANK:-13}"
ALPHA="${ALPHA:-26}"
LOG_DIR="$EXP_ROOT/logs/matched_hidden_layer_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"

run_layer_job() {
  local gpu="$1"
  local layer="$2"
  local seed="$3"
  local tag="matched_layer${layer}_lora_r${RANK}_seed${seed}"
  local model out_dir
  model="$(config_model_slug "$CONFIG")"
  out_dir="$(experiment_dir retrieval "$model" hidden-lora "layer${layer}__r${RANK}__seed${seed}")"
  local targets="layers.${layer}.self_attn.q_proj,layers.${layer}.self_attn.k_proj,layers.${layer}.self_attn.v_proj,layers.${layer}.self_attn.o_proj"
  log_tee "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant hidden_lora \
    --output-dir "$out_dir" \
    --lora-rank "$RANK" \
    --lora-alpha "$ALPHA" \
    --lora-target-modules "$targets" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log_tee "DONE gpu=$gpu tag=$tag"
}

declare -a JOBS=()
for layer in "${LAYERS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    if has_metrics "*_matched_layer${layer}_lora_r${RANK}_seed${seed}"; then
      log_tee "SKIP existing layer=$layer rank=$RANK seed=$seed"
    else
      JOBS+=("${layer}|${seed}")
    fi
  done
done

log_tee "matched hidden layer sweep jobs=${#JOBS[@]} layers=${LAYERS[*]} seeds=${SEEDS[*]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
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
"$PY" "$EXP_ROOT/train/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log_tee "matched hidden layer sweep finished"
