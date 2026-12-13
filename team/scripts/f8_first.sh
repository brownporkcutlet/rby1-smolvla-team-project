#!/usr/bin/env bash
# Coordinator 2026-12-10 09:31 (plan 52-3): F8's stage-1 evaluation (T9) runs before F7's stage 1. F8's trainer (already running)
# inserts it behind F7's jobs, so this waits for that line and moves it before the first F7 job. Nothing else is changed.
#   setsid nohup bash ~/vla_lab_runs/scripts/f8_first.sh > ~/vla_lab_runs/logs/f8_first.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
until grep -qx 'eval_f8_r1 T9' "$LOGS/eval_jobs.txt" || [[ -f $M/train_f8_stopped || -f $RUNS/eval_f8_r1/T9/summary.json ]]; do sleep 15; done
r=$(python3 "$RUNS/scripts/queue_move.py" "$LOGS/eval_jobs.txt" 'eval_f8_r1 T9' '^eval_f7_r1 ')
echo "$(date '+%F %T') [f8-first] F8 stage-1 T9 before F7's stage 1: $r" | tee -a "$LOGS/exp_pipeline.log"
