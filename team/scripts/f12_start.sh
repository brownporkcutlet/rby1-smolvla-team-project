#!/usr/bin/env bash
# F12 by the coordinator's decision of 2026-12-12 04:14 (plan 52-12): the same 800 demonstrations as F10 (demo800) + F3 setting + 100,000 steps.
# One factor vs F10: training amount. From lerobot/smolvla_base, seed 1000, batch 16, last checkpoint only.
# LR schedule by the same rule as F3 (25K) / F5, F10 (50K): warm-up 1,000 steps, peak 1e-4, cosine decay stretched to the number of steps, floor 2.5e-6.
# Disk guard (coordinator): below 12 GiB free the training is stopped and the reason is logged.
#   setsid nohup bash ~/vla_lab_runs/scripts/f12_start.sh > ~/vla_lab_runs/logs/f12_start.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz
say() { echo "$(date '+%F %T') [f12] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
[[ -f $TABLE && -d $DATA ]] || { say "STOPPED: $TABLE or $DATA is missing"; exit 1; }
[[ -e $RUNS/smolvla_f12 ]] && { say "STOPPED: smolvla_f12 exists"; exit 1; }
( while kill -0 $$ 2>/dev/null; do
    if (( $(disk_gib) < 12 )); then
      say "DISK GUARD: free $(disk_gib) GiB < 12: stopping the F12 training"; echo "disk below 12 GiB" > "$M/f12_disk_stop"
      pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f12' ; break
    fi; sleep 60; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
STEPS=100000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f10_r3 ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f12 "$DATA" 9.5 "T2 T3 T10 T9 T1 T7 T4 T5 T6 T8" --policy.train_expert_only=false > "$LOGS/f12_train.out" 2>&1 < /dev/null
if [[ -f $M/train_f12_done ]]; then say "F12 training finished; its ten evaluations are queued"; else say "F12 training did NOT finish: $(grep STOPPED "$LOGS/f12_train.out" | tail -1 | cut -c1-200)"; fi
