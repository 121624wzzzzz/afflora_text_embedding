#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/afflora_text_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_afflora_input_0p6b.yaml}"
LOG_DIR="$EXP_ROOT/logs/retrieval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"
auto_gpu
env_banner "retrieval AffLoRA run started"

run_variant() {
  local variant="$1"
  local extra_args="${2:-}"
  local out_dir="$EXP_ROOT/outputs/retrieval/$(date +%Y%m%d_%H%M%S)_${variant}"
  log "start variant=$variant out=$out_dir"
  # shellcheck disable=SC2086
  "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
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
"$PY" "$EXP_ROOT/train/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"

log "retrieval AffLoRA run finished"
