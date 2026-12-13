#!/usr/bin/env bash
# Coordinator 2026-12-10 01:36 (plan 52-2): evaluation order F4 T10 -> F5 stage 1 -> F4's other six tasks if F4 >= 86
# -> F7 stage 1 -> F8 stage 1 -> F3 second round -> rest. f7_chain3.sh checks F4's verdict only once (right after F7), which
# is before F4's T10 has run, so this waiter queues F4's other six tasks when the verdict arrives: after any F4/F5 jobs still
# in the list, before everything else.
#   setsid nohup bash ~/vla_lab_runs/scripts/f4_rest.sh > ~/vla_lab_runs/logs/f4_rest.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; S=$RUNS/scripts
say() { echo "$(date '+%F %T') [f4-rest] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
say "start (pid $$): waits for logs/f4_verdict.txt"
until [[ -f $LOGS/f4_verdict.txt ]]; do sleep 30; done
if [[ $(cut -d' ' -f1 "$LOGS/f4_verdict.txt") == pass ]]; then
  python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" '^(eval_f7_r1|eval_f8_r1|eval_f6_r1|eval_f3_r[0-9]|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) ' \
    "eval_f4_r1 T4" "eval_f4_r1 T7" "eval_f4_r1 T1" "eval_f4_r1 T8" "eval_f4_r1 T5" "eval_f4_r1 T6"
  say "F4 $(cat "$LOGS/f4_verdict.txt"): its other six tasks are queued behind the F5 stage-1 jobs"
else
  say "F4 $(cat "$LOGS/f4_verdict.txt"): its other six tasks are NOT queued"
fi
