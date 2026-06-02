#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
LOG_DIR="$EXP_ROOT/logs/scheduler"
MONITOR_LOG="$LOG_DIR/monitor.log"
mkdir -p "$LOG_DIR"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] monitor started" | tee -a "$MONITOR_LOG"

while true; do
  {
    echo "----- $(date '+%Y-%m-%d %H:%M:%S') -----"
    if command -v atq >/dev/null 2>&1; then
      echo "[atq]"
      atq || true
    fi
    echo "[latest logs]"
    ls -td "$EXP_ROOT"/logs/* 2>/dev/null | sed -n '1,5p' || true
    latest_run_log="$(ls -td "$EXP_ROOT"/logs/20* 2>/dev/null | head -n 1 || true)"
    if [[ -n "$latest_run_log" ]]; then
      echo "[latest run tail: $latest_run_log]"
      tail -n 40 "$latest_run_log"/*.log 2>/dev/null || true
    fi
    echo "[summary]"
    if [[ -f "$EXP_ROOT/docs/summary.md" ]]; then
      tail -n 20 "$EXP_ROOT/docs/summary.md"
    else
      echo "summary not available yet"
    fi
  } >> "$MONITOR_LOG"

  if [[ -f "$EXP_ROOT/docs/summary.md" ]] && ! atq 2>/dev/null | grep -q .; then
    latest_run_log="$(ls -td "$EXP_ROOT"/logs/20* 2>/dev/null | head -n 1 || true)"
    if [[ -n "$latest_run_log" ]] && grep -R "embedding AffLoRA run finished" "$latest_run_log" >/dev/null 2>&1; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] monitor finished" | tee -a "$MONITOR_LOG"
      exit 0
    fi
  fi

  sleep 300
done
