#!/usr/bin/env bash
# Common shell utilities for AffLoRA experiment launchers.
# Source after defining EXP_ROOT and PY.

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log_tee() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_DIR:?}/runner.log"
}

choose_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); print $1, $2}' \
      | sort -k2,2n \
      | awk 'NR==1 {print $1}'
  fi
}

auto_gpu() {
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    local gpu
    gpu="$(choose_gpu || true)"
    if [[ -n "$gpu" ]]; then
      export CUDA_VISIBLE_DEVICES="$gpu"
    fi
  fi
}

has_metrics() {
  local pattern="$1"
  local path
  for path in "${EXP_ROOT:?}"/outputs/retrieval/$pattern; do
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

env_banner() {
  local title="$1"
  {
    log "$title"
    log "EXP_ROOT=$EXP_ROOT"
    log "PY=$PY"
    log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    "$PY" -V
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi
    fi
  } | tee "$LOG_DIR/env.log"
}
