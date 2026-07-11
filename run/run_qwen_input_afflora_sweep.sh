#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-4b}"
case "$MODEL" in
  4b) DEFAULT_GPUS="5 6 7" ;;
  8b) DEFAULT_GPUS="2 3 4 5 6 7" ;;
  *)  echo "Usage: $0 {4b|8b}" >&2; exit 1 ;;
esac

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="$EXP_ROOT/configs/retrieval_${MODEL^^}.yaml"
GPU_LIST=(${GPU_LIST:-$DEFAULT_GPUS})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
RANKS=(${RANKS:-64 128 256})
S1S=(${S1S:-10 14 18})
SEEDS=(${SEEDS:-42 43 44})
BIAS="${BIAS:-0.5}"
LOG_DIR="$EXP_ROOT/logs/qwen${MODEL}_input_afflora_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"

run_job() {
  local gpu="$1"
  local rank="$2"
  local s1="$3"
  local seed="$4"
  local alpha s1_tag bias_tag tag out_dir
  alpha="$(alpha_from_s1_rank "$s1" "$rank")"
  s1_tag="$(tag_float "$s1")"
  bias_tag="$(tag_float "$BIAS")"
  tag="qwen${MODEL}_input_aff_r${rank}_s${s1_tag}_b${bias_tag}_seed${seed}"
  out_dir="$(experiment_dir retrieval "qwen3-${MODEL}" afflora "r${rank}__scale${s1_tag}__bias${bias_tag}__seed${seed}")"
  log_tee "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant afflora \
    --output-dir "$out_dir" \
    --afflora-rank "$rank" \
    --afflora-alpha "$alpha" \
    --afflora-bias-scale "$BIAS" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log_tee "DONE gpu=$gpu tag=$tag"
}

declare -a JOBS=()
for rank in "${RANKS[@]}"; do
  for s1 in "${S1S[@]}"; do
    for seed in "${SEEDS[@]}"; do
      s1_tag="$(tag_float "$s1")"
      bias_tag="$(tag_float "$BIAS")"
      if has_metrics "*_qwen${MODEL}_input_aff_r${rank}_s${s1_tag}_b${bias_tag}_seed${seed}"; then
        log_tee "SKIP existing rank=$rank s1=$s1 bias=$BIAS seed=$seed"
      else
        JOBS+=("${rank}|${s1}|${seed}")
      fi
    done
  done
done

log_tee "qwen${MODEL} input-AffLoRA sweep jobs=${#JOBS[@]} ranks=${RANKS[*]} s1=${S1S[*]} seeds=${SEEDS[*]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "$LOG_DIR/nvidia_smi_start.log" >/dev/null
fi

running=0
gpu_idx=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r rank s1 seed <<< "$job"
  gpu="${GPU_LIST[$gpu_idx]}"
  gpu_idx=$(((gpu_idx + 1) % ${#GPU_LIST[@]}))
  run_job "$gpu" "$rank" "$s1" "$seed" &
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait -n
    running=$((running - 1))
  fi
done

wait
"$PY" "$EXP_ROOT/train/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log_tee "qwen${MODEL} input-AffLoRA sweep finished"
