#!/usr/bin/env bash
# F11 by the coordinator's decision of 2026-12-11 07:30 (plan 52-10): demo800h (demo800 with the 50 base T9 demonstrations replaced by
# T9_h12, push command +1.6 cm) + F3 setting + 50,000 steps. One factor vs F10. Starts when the F10 training has ended. Last new training.
# Stage 1 = T9 only (line: F11 T9 >= F10 T9 and under-push <= F10's; judged by hand, both numbers are needed).
#   setsid nohup bash ~/vla_lab_runs/scripts/f11_chain.sh > ~/vla_lab_runs/logs/f11_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo800h; TABLE=$LOGS/f1/fk_table_demo800h.npz
say() { echo "$(date '+%F %T') [f11-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HOLD=0; KEEP=""
release() { [[ -n $KEEP ]] && kill "$KEEP" 2>/dev/null; (( HOLD )) || return; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; HOLD=0; }
trap release EXIT
say "start (pid $$): waits for the end of the F10 training and for demo800h"
until [[ -f $M/train_f10_done || -f $M/train_f10_stopped ]]; do sleep 1; done
# one simulator stays held across the hand-over (F10's trainer removes the marker when it exits)
( while kill -0 $$ 2>/dev/null; do touch "$M/train_pending"; echo 1 > "$RUNS/MAX_EVAL_LANES"; sleep 1; done ) & KEEP=$!; HOLD=1
while pgrep -f '^bash [^ ]*full_train\.sh f10 ' > /dev/null; do sleep 1; done
[[ -f $M/train_f10_done ]] || say "note: F10 did not train to the end ($(ls "$M" | grep -E '^train_f10' | tr '\n' ' ')); F11 starts anyway (it does not depend on F10's model)"
n=0; until [[ -f $M/d800h_ready ]]; do [[ -f $M/d800h_stopped ]] && { say "STOPPED: demo800h was not built ($(cat "$M/d800h_stopped"))"; exit 1; }; (( n++ % 60 == 0 )) && say "waits for demo800h"; sleep 5; done
[[ -f $TABLE && -d $DATA ]] || { say "STOPPED: $TABLE or $DATA is missing"; exit 1; }
say "F11 (demo800h, F3 setting, 50,000 steps) starts when one simulator is left"
kill "$KEEP" 2>/dev/null; KEEP=""; touch "$M/train_pending"; HOLD=0   # full_train.sh owns the hold from here
STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f6_r1 ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f11 "$DATA" 9.5 "T9" --policy.train_expert_only=false > "$LOGS/f11_train.out" 2>&1 < /dev/null
if [[ -f $M/train_f11_done ]]; then say "F11 training finished; its stage-1 evaluation (T9) is queued"; else say "F11 training did NOT finish: $(grep STOPPED "$LOGS/f11_train.out" | tail -1 | cut -c1-200)"; fi
