#!/usr/bin/env bash
# F10 by the coordinator's rule of 2026-12-10 15:32 (plan 52-8; recorded in logs/predictions_resume_1207.md, "10", before any F9 result):
#   F10 = 800 demonstrations, F3 setting, 50,000 steps (one factor vs F6: T1/T7 demonstrations; one factor vs F9: training amount).
#   When the F6 training has ended: if F9's T1 + T7 >= 87 (F3's 81 + 6) F10 starts at once; if F9's T1/T7 are not finished yet it
#   waits for them (one simulator stays held meanwhile) and decides by the same line; below 87 no training starts (two simulators).
# F10's stage 1 (T1, T7) is queued by its trainer; whether its other tasks are evaluated is decided by the coordinator (needs F6's T1/T7).
#   setsid nohup bash ~/vla_lab_runs/scripts/f10_chain.sh > ~/vla_lab_runs/logs/f10_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
D800=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz; LINE=87
LOW='^(eval_f7_r1|eval_f3_r[0-9]|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '
say() { echo "$(date '+%F %T') [f10-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/$1/$2/summary.json"; }
HOLD=0
release() { (( HOLD )) || return; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; HOLD=0; }
trap release EXIT
say "start (pid $$): waits for the end of the F6 training"
until [[ -f $M/train_f6_done || -f $M/train_f6_stopped ]] || grep -q 'F6 is NOT trained' "$LOGS/f6_chain.out" 2>/dev/null; do sleep 2; done
if [[ ! -f $M/train_f6_done ]]; then say "F6 did not train to the end ($(ls "$M" | grep -E '^train_f6' | tr '\n' ' ')): the F10 rule has no trigger; nothing is started"; exit 0; fi
while pgrep -f '^bash [^ ]*full_train\.sh f6 ' > /dev/null; do sleep 1; done
touch "$M/train_pending"; echo 1 > "$RUNS/MAX_EVAL_LANES"; HOLD=1      # hold one simulator until the decision
n=0; until [[ -f $RUNS/eval_f9_r1/T1/summary.json && -f $RUNS/eval_f9_r1/T7/summary.json ]]; do
  [[ -f $M/train_f9_stopped ]] && { say "F9 did not train: F10 is NOT started"; exit 0; }
  (( n++ % 30 == 0 )) && say "F6 ended; F10 waits for F9's T1 and T7 (one simulator held)"; touch "$M/train_pending"; sleep 60
done
SUM=$(( $(succ eval_f9_r1 T1) + $(succ eval_f9_r1 T7) ))
if (( SUM < LINE )); then say "F10 decision: F9 T1 + T7 = $SUM (< $LINE) -> F10 is NOT started; two simulators"; exit 0; fi
say "F10 decision: F9 T1 + T7 = $SUM (>= $LINE) -> F10 (800 demonstrations, F3 setting, 50,000 steps) starts when one simulator is left"
[[ -f $TABLE ]] || { say "STOPPED: $TABLE is missing"; exit 1; }
HOLD=0   # full_train.sh owns the hold from here
STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE="$LOW" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f10 "$D800" 9.5 "T1 T7" --policy.train_expert_only=false > "$LOGS/f10_train.out" 2>&1 < /dev/null
if [[ -f $M/train_f10_done ]]; then say "F10 training finished; its stage-1 evaluations (T1 T7) are queued"; else say "F10 training did NOT finish: $(grep STOPPED "$LOGS/f10_train.out" | tail -1 | cut -c1-200)"; fi
