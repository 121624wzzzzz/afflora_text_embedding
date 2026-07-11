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
  # Sweep scripts created before the readable-name migration still pass legacy
  # glob patterns. Resolve those through the recorded old -> new mapping.
  local mapping="${EXP_ROOT:?}/docs/retrieval_name_migration.json"
  if [[ -f "$mapping" ]]; then
    "$PY" - "$mapping" "$pattern" "$EXP_ROOT/outputs/retrieval" <<'PY'
import fnmatch, json, sys
from pathlib import Path
mapping, pattern, outputs = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
for item in json.loads(mapping.read_text(encoding="utf-8")):
    if fnmatch.fnmatch(item["old_name"], pattern) and (outputs / item["new_name"] / "metrics.json").is_file():
        raise SystemExit(0)
raise SystemExit(1)
PY
    return $?
  fi
  return 1
}

tag_float() {
  local value="$1"
  echo "${value/./p}"
}

# Build readable experiment paths. Keep the timestamp last so directory listings
# group runs by model and method instead of by launch time.
experiment_dir() {
  local task="$1"
  local model="$2"
  local variant="$3"
  local details="${4:-}"
  local stamp
  stamp="$(date +%Y%m%d-%H%M%S)"
  if [[ -n "$details" ]]; then
    echo "${EXP_ROOT:?}/outputs/${task}/${model}__${variant}__${details}__${stamp}"
  else
    echo "${EXP_ROOT:?}/outputs/${task}/${model}__${variant}__${stamp}"
  fi
}

config_model_slug() {
  local config="$1"
  local model_path model_name
  model_path="$(awk '$1 == "path:" {print $2; exit}' "$config")"
  model_name="${model_path##*/}"
  case "$model_name" in
    Qwen3-Embedding-0.6B) echo "qwen3-0.6b" ;;
    Qwen3-Embedding-4B) echo "qwen3-4b" ;;
    Qwen3-Embedding-8B) echo "qwen3-8b" ;;
    BGE-M3) echo "bge-m3" ;;
    *) echo "${model_name,,}" ;;
  esac
}

config_seed() {
  awk '$1 == "seed:" {print $2; exit}' "$1"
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
