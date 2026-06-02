#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="/home/wz/projects/mypro/im_exp/models/afflora_embedding"
LOG_DIR="$EXP_ROOT/logs/scheduler"
mkdir -p "$LOG_DIR"

RUN_CMD="cd '$EXP_ROOT' && bash '$EXP_ROOT/scripts/run_main.sh' >> '$LOG_DIR/at_run.log' 2>&1"
STAMP="$(date '+%Y-%m-%d %H:%M:%S')"

if command -v at >/dev/null 2>&1; then
  JOB_OUT="$(printf "%s\n" "$RUN_CMD" | at 06:30 2>&1)"
  {
    echo "scheduled_at=$STAMP"
    echo "method=at"
    echo "$JOB_OUT"
    echo "command=$RUN_CMD"
  } | tee "$LOG_DIR/schedule_0630.status"
else
  nohup bash -lc "sleep \$(( \$(date -d '06:30 today' +%s) - \$(date +%s) )); $RUN_CMD" \
    >> "$LOG_DIR/nohup_scheduler.log" 2>&1 &
  {
    echo "scheduled_at=$STAMP"
    echo "method=nohup_sleep"
    echo "pid=$!"
    echo "command=$RUN_CMD"
  } | tee "$LOG_DIR/schedule_0630.status"
fi
