#!/usr/bin/env bash
# Plan 52-13: staged evaluation of F12. Stage now, stage again after the trainer re-inserts all ten lines, then hand over to stage_finish.sh.
#   setsid nohup bash f12_stage.sh > logs/f12_stage.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
say() { echo "$(date '+%F %T') [f12-stage] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
stage() { local k; for k in 1 2 3 4 5; do O=$(python3 "$S/f12_stage.py" "$LOGS/eval_jobs.txt" 2>&1) && { say "$1: $O"; return 0; }; sleep 2; done; say "STOPPED: could not stage the F12 lines ($O)"; return 1; }
stage "now" || exit 1
# the trainer inserts all ten lines when it ends (queue_insert adds the six that are missing): remove them again at once
until grep -q '\[f12\] stage-1 evaluations queued' "$LOGS/baseline_pipeline.log" "$LOGS/exp_pipeline.log" 2>/dev/null; do
  pgrep -f 'full_train.sh f12 ' > /dev/null || { sleep 20; grep -q '\[f12\] stage-1 evaluations queued' "$LOGS/baseline_pipeline.log" "$LOGS/exp_pipeline.log" 2>/dev/null || { say "STOPPED: the F12 trainer is gone without queueing its evaluations"; exit 1; }; }
  sleep 5
done
stage "after the trainer's insert" || exit 1
LOWER='^eval_f10_r3 ' exec bash "$S/stage_finish.sh" f12 "T3 T10 T2 T9" eval_f10_r1 155 "T1 T7 T4 T5 T6 T8"
