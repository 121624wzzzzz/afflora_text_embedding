#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_afflora_input_0p6b.yaml}"
LOG_DIR="$EXP_ROOT/logs/retrieval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs_retrieval" "$EXP_ROOT/docs"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

choose_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); print $1, $2}' \
      | sort -k2,2n \
      | awk 'NR==1 {print $1}'
  fi
}

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU="$(choose_gpu || true)"
  if [[ -n "$GPU" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
  fi
fi

{
  log "retrieval AffLoRA run started"
  log "EXP_ROOT=$EXP_ROOT"
  log "PY=$PY"
  log "CONFIG=$CONFIG"
  log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  "$PY" -V
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
  fi
} | tee "$LOG_DIR/env.log"

run_variant() {
  local variant="$1"
  local extra_args="${2:-}"
  local out_dir="$EXP_ROOT/outputs_retrieval/$(date +%Y%m%d_%H%M%S)_${variant}"
  log "start variant=$variant out=$out_dir"
  # shellcheck disable=SC2086
  "$PY" "$EXP_ROOT/scripts/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant "$variant" \
    --output-dir "$out_dir" \
    $extra_args \
    2>&1 | tee "$LOG_DIR/${variant}.log"
  log "done variant=$variant"
}

run_variant frozen_base
run_variant hidden_lora
run_variant afflora
"$PY" "$EXP_ROOT/scripts/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"

log "retrieval AffLoRA run finished"
