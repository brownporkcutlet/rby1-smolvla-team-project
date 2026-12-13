#!/usr/bin/env bash
# F9 (coordinator 2026-12-10 09:31, plan 52-3) = F4 with one factor changed: T1 and T7 demonstrations 50 -> 100 (800 demonstrations).
# Same as F4 otherwise: F3 setting (VLM trained, hand-position loss 15.369), 25,000 steps, batch 16, seed 1000, checkpoints/last.
# Starts when the merged 800 set is ready (marker d800_ready) and no other training runs (full_train.sh waits for that itself and
# never interrupts an evaluation). Stage 1 = T1 + T7; rule fixed beforehand: sum >= F4's T1 + T7 (from F4's other six tasks) + 6
# -> the other eight tasks are evaluated.
#   setsid nohup bash ~/vla_lab_runs/scripts/f9_chain.sh > ~/vla_lab_runs/logs/f9_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
D800=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz
LOW='^(eval_f7_r1|eval_f3_r[0-9]|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '   # F9's jobs go before F7's stage 1 and the repeat rounds
say() { echo "$(date '+%F %T') [f9-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/$1/$2/summary.json"; }
say "start (pid $$): waits for the 800-demonstration set"
until [[ -f $M/d800_ready || -f $M/d800_stopped ]]; do sleep 20; done
if [[ ! -f $M/d800_ready ]]; then say "800 set stopped ($(cut -c1-160 "$M/d800_stopped")): F9 is NOT trained"; exit 1; fi
[[ -f $TABLE ]] || { say "STOPPED: $TABLE is missing"; rm -f "$M/d800_handover"; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; exit 1; }
STEPS=25000 MIN_DISK_GIB=15 STAGE1_BEFORE="$LOW" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f9 "$D800" 9.5 "T1 T7" --policy.train_expert_only=false > "$LOGS/f9_train.out" 2>&1 < /dev/null
rm -f "$M/d800_handover"
if [[ ! -f $M/train_f9_done ]]; then say "F9 training did NOT finish: $(grep STOPPED "$LOGS/f9_train.out" | tail -1 | cut -c1-200)"; exit 1; fi
say "F9 training finished; its stage-1 evaluations (T1 T7) are queued; the rule needs F4's T1 and T7"
until [[ -f $RUNS/eval_f4_r1/T1/summary.json && -f $RUNS/eval_f4_r1/T7/summary.json ]]; do sleep 60; done
MIN=$(( $(succ eval_f4_r1 T1) + $(succ eval_f4_r1 T7) + 6 ))
say "F9 stage-1 line: T1 + T7 >= $MIN (F4 $(succ eval_f4_r1 T1) + $(succ eval_f4_r1 T7), plus 6)"
LOWER="$LOW" bash "$S/stage_finish.sh" f9 "T1 T7" eval_f4_r1 "$MIN" "T3 T10 T2 T9 T4 T8 T5 T6" > "$LOGS/f9_stage_finish.out" 2>&1 < /dev/null
say "chain ends"
