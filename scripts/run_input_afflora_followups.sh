#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG_0P6B="$EXP_ROOT/configs/retrieval_afflora_input_0p6b.yaml"
CONFIG_4B="$EXP_ROOT/configs/retrieval_afflora_input_4b.yaml"
CONFIG_8B="$EXP_ROOT/configs/retrieval_afflora_input_8b.yaml"
GPU_LIST=(${GPU_LIST:-5 6 7})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
LOG_DIR="$EXP_ROOT/logs/input_afflora_followups_$(date +%Y%m%d_%H%M%S)"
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

alpha_from_s1_rank() {
  local s1="$1"
  local rank="$2"
  python3 - <<PY
print(float("$s1") * int("$rank"))
PY
}

tag_float() {
  local value="$1"
  echo "${value/./p}"
}

run_train() {
  local gpu="$1"
  local tag="$2"
  shift 2
  local out_dir="$EXP_ROOT/outputs_retrieval/$(date +%Y%m%d_%H%M%S)_${tag}"
  log "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/scripts/train_embedding_retrieval.py" \
    --output-dir "$out_dir" \
    "$@" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log "DONE gpu=$gpu tag=$tag"
}

run_combo_job() {
  local gpu="$1"
  local s1="$2"
  local bias="$3"
  local seed="$4"
  local alpha
  alpha="$(alpha_from_s1_rank "$s1" 64)"
  local s1_tag bias_tag
  s1_tag="$(tag_float "$s1")"
  bias_tag="$(tag_float "$bias")"
  local tag="hidden_r8_input_aff_r64_s${s1_tag}_b${bias_tag}_seed${seed}"
  run_train "$gpu" "$tag" \
    --config "$CONFIG_0P6B" \
    --variant afflora_hidden_lora \
    --afflora-rank 64 \
    --afflora-alpha "$alpha" \
    --afflora-bias-scale "$bias" \
    --lora-rank 8 \
    --lora-alpha 16 \
    --seed "$seed"
}

run_aff_rank_job() {
  local gpu="$1"
  local rank="$2"
  local s1="$3"
  local seed="$4"
  local alpha
  alpha="$(alpha_from_s1_rank "$s1" "$rank")"
  local s1_tag
  s1_tag="$(tag_float "$s1")"
  local tag="input_aff_r${rank}_s${s1_tag}_b0p5_seed${seed}"
  run_train "$gpu" "$tag" \
    --config "$CONFIG_0P6B" \
    --variant afflora \
    --afflora-rank "$rank" \
    --afflora-alpha "$alpha" \
    --afflora-bias-scale 0.5 \
    --seed "$seed"
}

run_big_aff_job() {
  local gpu="$1"
  local model_tag="$2"
  local config="$3"
  local seed="$4"
  local tag="${model_tag}_input_aff_r64_s14_b0p5_seed${seed}"
  run_train "$gpu" "$tag" \
    --config "$config" \
    --variant afflora \
    --afflora-rank 64 \
    --afflora-alpha 896 \
    --afflora-bias-scale 0.5 \
    --seed "$seed"
}

run_emb_lora_job() {
  local gpu="$1"
  local rank="$2"
  local seed="$3"
  local alpha=$((rank * 2))
  local tag="emb_lora_r${rank}_seed${seed}"
  run_train "$gpu" "$tag" \
    --config "$CONFIG_0P6B" \
    --variant emb_lora \
    --lora-rank "$rank" \
    --lora-alpha "$alpha" \
    --seed "$seed"
}

declare -a JOBS=()

# AffLoRA + hidden LoRA: 0.6B, hidden r8 plus input-AffLoRA r64.
for seed in 42 43 44; do
  for s1 in 10 14; do
    for bias in 0.5 1; do
      s1_tag="$(tag_float "$s1")"
      bias_tag="$(tag_float "$bias")"
      if has_metrics "*_hidden_r8_input_aff_r64_s${s1_tag}_b${bias_tag}_seed${seed}" || { [[ "$s1" == "10" && "$bias" == "0.5" ]] && has_metrics "*_hidden_r8_input_aff_r64_s10_seed${seed}"; }; then
        log "SKIP existing combo s1=$s1 bias=$bias seed=$seed"
      else
        JOBS+=("combo|${s1}|${bias}|${seed}")
      fi
    done
  done
done

# AffLoRA rank sweep around the best r64 scale.
for rank in 16 32 128; do
  for s1 in 10 14 18; do
    for seed in 42 43 44; do
      s1_tag="$(tag_float "$s1")"
      if has_metrics "*_input_aff_r${rank}_s${s1_tag}_b0p5_seed${seed}"; then
        log "SKIP existing aff rank=$rank s1=$s1 seed=$seed"
      else
        JOBS+=("affrank|${rank}|${s1}|${seed}")
      fi
    done
  done
done

# 4B/8B input-AffLoRA smoke tests, three seeds each.
for seed in 42 43 44; do
  if has_metrics "*_qwen4b_input_aff_r64_s14_b0p5_seed${seed}"; then
    log "SKIP existing qwen4b aff seed=$seed"
  else
    JOBS+=("bigaff|qwen4b|${CONFIG_4B}|${seed}")
  fi
  if has_metrics "*_qwen8b_input_aff_r64_s14_b0p5_seed${seed}"; then
    log "SKIP existing qwen8b aff seed=$seed"
  else
    JOBS+=("bigaff|qwen8b|${CONFIG_8B}|${seed}")
  fi
done

# Ordinary embedding LoRA multi-rank baseline.
for rank in 1 2 4 8; do
  for seed in 42 43 44; do
    if has_metrics "*_emb_lora_r${rank}_seed${seed}"; then
      log "SKIP existing emb_lora rank=$rank seed=$seed"
    else
      JOBS+=("emblora|${rank}|0|${seed}")
    fi
  done
done

log "input AffLoRA followups jobs=${#JOBS[@]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "$LOG_DIR/nvidia_smi_start.log" >/dev/null
fi

running=0
gpu_idx=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r kind a b c <<< "$job"
  gpu="${GPU_LIST[$gpu_idx]}"
  gpu_idx=$(((gpu_idx + 1) % ${#GPU_LIST[@]}))
  case "$kind" in
    combo)
      run_combo_job "$gpu" "$a" "$b" "$c" &
      ;;
    affrank)
      run_aff_rank_job "$gpu" "$a" "$b" "$c" &
      ;;
    bigaff)
      run_big_aff_job "$gpu" "$a" "$b" "$c" &
      ;;
    emblora)
      run_emb_lora_job "$gpu" "$a" "$c" &
      ;;
    *)
      log "unknown job kind=$kind"
      exit 1
      ;;
  esac
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait -n
    running=$((running - 1))
  fi
done

wait
"$PY" "$EXP_ROOT/scripts/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log "input AffLoRA followups finished"
