#!/usr/bin/env bash
# Keeps the GPU busy after F3: starts the next full training as soon as F3 has ended. M3 if its merged dataset is ready
# (markers/m3_merge_done), otherwise F1b = F1 with lambda x4 (61.476). New evaluations are held from the last minute of F3 until
# the next training has started (released here, also on failure).
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
say() { echo "$(date '+%F %T') [next-train] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
say "start (pid $$): waits for the end of the F3 training"
until (( $(grep -c 'step:' "$LOGS/train_f3.log" 2>/dev/null) >= 249 )) || [[ -f $M/train_f3_done || -f $M/train_f3_stopped ]]; do sleep 15; done
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
until [[ -f $M/train_f3_done || -f $M/train_f3_stopped ]]; do sleep 5; done
while pgrep -f 'train_smolvl[a].py|train_scree[n].py' > /dev/null; do sleep 3; done
if [[ -f $M/m3_merge_done && -f $EXP/merged/RBY1-T1-T10-m3/meta/info.json ]]; then
  NAME=m3; say "next training: M3 (merged dataset ready)"
  MIN_DISK_GIB=20 bash "$S/full_train.sh" m3 "$EXP/merged/RBY1-T1-T10-m3" 7.0 "$(cat "$LOGS/m3_stage1_tasks.txt" 2>/dev/null || echo 'T1 T2 T5 T4 T7')" > "$LOGS/m3_train.out" 2>&1 < /dev/null &
else
  NAME=f1b; say "next training: F1b (hand-position loss, lambda 61.476); the M3 dataset is not ready"
  MIN_DISK_GIB=20 TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=61.476 FK_TABLE_FILE=$LOGS/f1/fk_table_combo.npz \
    bash "$S/full_train.sh" f1b "$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55" 7.0 "T10 T3" > "$LOGS/f1b_train.out" 2>&1 < /dev/null &
fi
TP=$!
until grep -q "training start\|STOPPED" "$LOGS/${NAME}_train.out" 2>/dev/null; do sleep 5; done
sleep 60
release; say "$NAME training $(grep -q 'training start' "$LOGS/${NAME}_train.out" && echo started || echo "did NOT start: $(grep STOPPED "$LOGS/${NAME}_train.out" | tail -1 | cut -c1-200)"); evaluation hold released"
wait $TP
