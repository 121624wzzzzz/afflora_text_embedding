#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_afflora.yaml}"
LOG_DIR="$EXP_ROOT/logs/retrieval_followup_$(date +%Y%m%d_%H%M%S)"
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
  log "retrieval follow-up started"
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
  local tag="$1"
  local variant="$2"
  local extra_args="${3:-}"
  local out_dir="$EXP_ROOT/outputs_retrieval/$(date +%Y%m%d_%H%M%S)_${tag}"
  log "start tag=$tag variant=$variant out=$out_dir args=$extra_args"
  # shellcheck disable=SC2086
  "$PY" "$EXP_ROOT/scripts/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant "$variant" \
    --output-dir "$out_dir" \
    $extra_args \
    2>&1 | tee "$LOG_DIR/${tag}.log"
  log "done tag=$tag"
}

# 1) Approximately parameter-matched LoRA: one transformer layer, rank 3.
# q/k/v/o LoRA on one Qwen3-0.6B layer is about 30.7k params, close to AffLoRA's 33.8k.
run_variant matched_lora_r3_layer27 hidden_lora " --lora-rank 3 --lora-alpha 6 --lora-target-modules layers.27.self_attn.q_proj,layers.27.self_attn.k_proj,layers.27.self_attn.v_proj,layers.27.self_attn.o_proj"

# 2) Ordinary LoRA on the token embedding matrix. Rank 1 is the minimum PEFT LoRA rank.
run_variant emb_lora_r1 emb_lora " --lora-rank 1 --lora-alpha 2"

# 3) Full fine-tuning. Use a smaller LR and fp32 parameters for stable updates on the small SciFact set.
run_variant full_finetune full_finetune " --learning-rate 0.00002 --torch-dtype fp32"

"$PY" "$EXP_ROOT/scripts/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log "retrieval follow-up finished"
