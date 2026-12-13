#!/usr/bin/env bash
# Plan 52-17 item 4 (2026-12-12 14:04): F12 is evaluated on T3 and T10 first; T3 + T10 >= 67 (F10's 61 + 6) -> T2, T9, then the other six.
# Replaces f12_stage.sh (plan 52-13: four tasks first, >= 155). Stage now, stage again after the trainer re-inserts all ten lines,
# then hand over to stage_finish.sh.
#   setsid nohup bash f12_stage2.sh > logs/f12_stage2.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
say() { echo "$(date '+%F %T') [f12-stage] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
stage() { local k; for k in 1 2 3 4 5; do O=$(python3 "$S/stage_keep.py" "$LOGS/eval_jobs.txt" eval_f12_r1 T3 T10 2>&1) && { say "$1: $O"; return 0; }; sleep 2; done; say "STOPPED: could not stage the F12 lines ($O)"; return 1; }
queued() { sed -n '/04:46:25 \[f12\] full training queued/,$p' "$LOGS/baseline_pipeline.log" | grep -q '\[f12\] stage-1 evaluations queued'; }
stage "now (52-17: T3 and T10 only)" || exit 1
until queued; do
  if ! pgrep -f 'full_train\.sh f12 ' > /dev/null; then sleep 20; queued || { say "STOPPED: the F12 trainer is gone without queueing its evaluations"; exit 1; }; fi
  sleep 5
done
stage "after the trainer's insert" || exit 1
LOWER='^eval_f10_r[23] ' exec bash "$S/stage_finish.sh" f12 "T3 T10" eval_f10_r1 67 "T2 T9 T1 T7 T4 T5 T6 T8"
