#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_0.6B.yaml}"
LOG_DIR="$EXP_ROOT/logs/retrieval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"
auto_gpu
env_banner "retrieval AffLoRA run started"

run_variant() {
  local variant="$1"
  local extra_args="${2:-}"
  local model seed out_dir
  model="$(config_model_slug "$CONFIG")"
  seed="$(config_seed "$CONFIG")"
  out_dir="$(experiment_dir retrieval "$model" "${variant//_/-}" "seed${seed}")"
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
