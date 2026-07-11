#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="${CONFIG:-$EXP_ROOT/configs/retrieval_0.6B.yaml}"
LOG_DIR="$EXP_ROOT/logs/retrieval_followup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$EXP_ROOT/outputs/retrieval" "$EXP_ROOT/docs"
source "$EXP_ROOT/run/common.sh"
auto_gpu
env_banner "retrieval follow-up started"

run_variant() {
  local tag="$1"
  local variant="$2"
  local extra_args="${3:-}"
  local model seed out_dir
  model="$(config_model_slug "$CONFIG")"
  seed="$(config_seed "$CONFIG")"
  out_dir="$(experiment_dir retrieval "$model" "${variant//_/-}" "${tag}__seed${seed}")"
  log "start tag=$tag variant=$variant out=$out_dir args=$extra_args"
  # shellcheck disable=SC2086
  "$PY" "$EXP_ROOT/train/train_embedding_retrieval.py" \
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

"$PY" "$EXP_ROOT/train/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log "retrieval follow-up finished"
