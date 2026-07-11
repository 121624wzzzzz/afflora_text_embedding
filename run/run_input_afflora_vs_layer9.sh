#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_0.6B.yaml}"
GPU_LIST=(${GPU_LIST:-5 7})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
LOG_DIR="$EXP_ROOT/logs/input_afflora_vs_layer9_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"

run_aff_job() {
  local gpu="$1"
  local s1="$2"
  local bias="$3"
  local seed="$4"
  local alpha
  alpha="$(python3 - <<PY
print(float("$s1") * 64)
PY
)"
  local s1_tag="${s1/./p}"
  local bias_tag="${bias/./p}"
  local alpha_tag="${alpha/./p}"
  local tag="input_aff_r64_s${s1_tag}_a${alpha_tag}_b${bias_tag}_seed${seed}"
  local model out_dir
  model="$(config_model_slug "$CONFIG")"
  out_dir="$(experiment_dir retrieval "$model" afflora "r64__scale${s1_tag}__alpha${alpha_tag}__bias${bias_tag}__seed${seed}")"
  log_tee "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant afflora \
    --output-dir "$out_dir" \
    --afflora-rank 64 \
    --afflora-alpha "$alpha" \
    --afflora-bias-scale "$bias" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log_tee "DONE gpu=$gpu tag=$tag"
}

run_layer_job() {
  local gpu="$1"
  local seed="$2"
  local tag="matched_layer9_lora_r13_seed${seed}"
  local model out_dir
  model="$(config_model_slug "$CONFIG")"
  out_dir="$(experiment_dir retrieval "$model" hidden-lora "layer9__r13__seed${seed}")"
  local targets="layers.9.self_attn.q_proj,layers.9.self_attn.k_proj,layers.9.self_attn.v_proj,layers.9.self_attn.o_proj"
  log_tee "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant hidden_lora \
    --output-dir "$out_dir" \
    --lora-rank 13 \
    --lora-alpha 26 \
    --lora-target-modules "$targets" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log_tee "DONE gpu=$gpu tag=$tag"
}

declare -a JOBS=()
for seed in 42 43 44; do
  for s1 in 5 10 14; do
    for bias in 0.5 1; do
      s1_tag="${s1/./p}"
      bias_tag="${bias/./p}"
      if has_metrics "*_input_aff_r64_s${s1_tag}_*_b${bias_tag}_seed${seed}"; then
        log_tee "SKIP existing input_aff s1=$s1 bias=$bias seed=$seed"
      else
        JOBS+=("aff|${s1}|${bias}|${seed}")
      fi
    done
  done
  if has_metrics "*_matched_layer9_lora_r13_seed${seed}"; then
    log_tee "SKIP existing layer9 seed=$seed"
  else
    JOBS+=("layer9|0|0|${seed}")
  fi
done

log_tee "input AffLoRA vs layer9 jobs=${#JOBS[@]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "$LOG_DIR/nvidia_smi_start.log" >/dev/null
fi

running=0
gpu_idx=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r kind s1 bias seed <<< "$job"
  gpu="${GPU_LIST[$gpu_idx]}"
  gpu_idx=$(((gpu_idx + 1) % ${#GPU_LIST[@]}))
  if [[ "$kind" == "aff" ]]; then
    run_aff_job "$gpu" "$s1" "$bias" "$seed" &
  else
    run_layer_job "$gpu" "$seed" &
  fi
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait -n
    running=$((running - 1))
  fi
done

wait
"$PY" "$EXP_ROOT/train/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log_tee "input AffLoRA vs layer9 finished"
