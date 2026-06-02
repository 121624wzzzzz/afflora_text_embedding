#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
PY="${PY:-/home/wz/anaconda3/envs/torch24/bin/python}"
CONFIG="$EXP_ROOT/configs/retrieval_afflora_input_8b.yaml"
GPU_LIST=(${GPU_LIST:-2 3 4 5 6 7})
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
RANKS=(${RANKS:-64 128 256})
S1S=(${S1S:-10 14 18})
SEEDS=(${SEEDS:-42 43 44})
BIAS="${BIAS:-0.5}"
LOG_DIR="$EXP_ROOT/logs/qwen8b_input_afflora_sweep_$(date +%Y%m%d_%H%M%S)"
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

tag_float() {
  local value="$1"
  echo "${value/./p}"
}

alpha_from_s1_rank() {
  local s1="$1"
  local rank="$2"
  python3 - <<PY
print(float("$s1") * int("$rank"))
PY
}

run_job() {
  local gpu="$1"
  local rank="$2"
  local s1="$3"
  local seed="$4"
  local alpha s1_tag bias_tag tag out_dir
  alpha="$(alpha_from_s1_rank "$s1" "$rank")"
  s1_tag="$(tag_float "$s1")"
  bias_tag="$(tag_float "$BIAS")"
  tag="qwen8b_input_aff_r${rank}_s${s1_tag}_b${bias_tag}_seed${seed}"
  out_dir="$EXP_ROOT/outputs_retrieval/$(date +%Y%m%d_%H%M%S)_${tag}"
  log "START gpu=$gpu tag=$tag"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$EXP_ROOT/scripts/train_embedding_retrieval.py" \
    --config "$CONFIG" \
    --variant afflora \
    --output-dir "$out_dir" \
    --afflora-rank "$rank" \
    --afflora-alpha "$alpha" \
    --afflora-bias-scale "$BIAS" \
    --seed "$seed" \
    > "$LOG_DIR/${tag}.log" 2>&1
  log "DONE gpu=$gpu tag=$tag"
}

declare -a JOBS=()
for rank in "${RANKS[@]}"; do
  for s1 in "${S1S[@]}"; do
    for seed in "${SEEDS[@]}"; do
      s1_tag="$(tag_float "$s1")"
      bias_tag="$(tag_float "$BIAS")"
      if has_metrics "*_qwen8b_input_aff_r${rank}_s${s1_tag}_b${bias_tag}_seed${seed}"; then
        log "SKIP existing rank=$rank s1=$s1 bias=$BIAS seed=$seed"
      else
        JOBS+=("${rank}|${s1}|${seed}")
      fi
    done
  done
done

log "qwen8b input-AffLoRA sweep jobs=${#JOBS[@]} ranks=${RANKS[*]} s1=${S1S[*]} seeds=${SEEDS[*]} gpus=${GPU_LIST[*]} max_parallel=$MAX_PARALLEL"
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
"$PY" "$EXP_ROOT/scripts/summarize_results.py" 2>&1 | tee "$LOG_DIR/summary.log"
log "qwen8b input-AffLoRA sweep finished"
