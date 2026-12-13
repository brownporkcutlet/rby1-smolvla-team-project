#!/usr/bin/env bash
# F4: full training on the 700-demonstration set (demo700 merge), started automatically when the F3 stage-1 verdict exists.
# Setting chosen by that verdict (fixed in logs/predictions_resume_1207.md): F3's T3 + T10 >= 30 -> F3 setting (VLM trained +
# hand-position loss, lambda 15.369, Jacobian table of the 700 set); otherwise F2 setting (VLM trained only).
# F3 >= 32: its other eight tasks are queued right after F2's. F3 = 30 or 31: its T2 and T9 are queued (needed as F4's reference).
# New evaluations are held from just before the verdict until the F4 training has started; released here, also on failure.
#   setsid nohup bash ~/vla_lab_runs/scripts/f4_chain.sh > ~/vla_lab_runs/logs/f4_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo700; TABLE=$LOGS/f1/fk_table_demo700.npz
say() { echo "$(date '+%F %T') [f4-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
nearly() { [[ -f $RUNS/eval_f3_r1/$1/summary.json ]] || (( $(ls "$RUNS"/eval_f3_r1/$1/episode_seed*.npz 2>/dev/null | wc -l) >= 49 )); }
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/eval_f3_r1/$1/summary.json"; }
say "start (pid $$): waits for the F3 stage-1 evaluations (T10, T3)"
until nearly T10 && nearly T3; do sleep 30; done
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
until [[ -f $RUNS/eval_f3_r1/T10/summary.json && -f $RUNS/eval_f3_r1/T3/summary.json ]]; do sleep 10; done
T3=$(succ T3); T10=$(succ T10); SUM=$(( T3 + T10 ))
Q='^(eval_f4_r1|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '
if (( SUM >= 32 )); then
  python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" "$Q" "eval_f3_r1 T2" "eval_f3_r1 T9" "eval_f3_r1 T4" "eval_f3_r1 T7" "eval_f3_r1 T1" "eval_f3_r1 T8" "eval_f3_r1 T5" "eval_f3_r1 T6" > /dev/null
  say "F3 stage 1: T3 $T3 + T10 $T10 = $SUM >= 32: PASSED; its other eight tasks are queued after F2's"
elif (( SUM >= 30 )); then
  python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" "$Q" "eval_f3_r1 T2" "eval_f3_r1 T9" > /dev/null
  say "F3 stage 1: T3 $T3 + T10 $T10 = $SUM (not passed, but >= 30): F3's T2 and T9 are queued as the reference for F4"
else
  say "F3 stage 1: T3 $T3 + T10 $T10 = $SUM: not passed"
fi
if (( SUM >= 30 )); then
  [[ -f $TABLE ]] || { say "STOPPED: $TABLE is missing"; echo "no Jacobian table" > "$M/train_f4_stopped"; exit 1; }
  echo "f3 (train_expert_only=false + hand-position loss, lambda 15.369)" > "$LOGS/f4_setting.txt"
  say "F4 setting: F3 (VLM trained + hand-position loss, lambda 15.369), 700 demonstrations"
  MIN_DISK_GIB=15 STAGE1_BEFORE="$Q" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
    bash "$S/full_train.sh" f4 "$DATA" 9.5 "T2 T3 T9 T10" --policy.train_expert_only=false > "$LOGS/f4_train.out" 2>&1 < /dev/null &
else
  echo "f2 (train_expert_only=false)" > "$LOGS/f4_setting.txt"
  say "F4 setting: F2 (VLM trained, lerobot's own loss), 700 demonstrations"
  MIN_DISK_GIB=15 STAGE1_BEFORE="$Q" \
    bash "$S/full_train.sh" f4 "$DATA" 9.5 "T2 T3 T9 T10" --policy.train_expert_only=false > "$LOGS/f4_train.out" 2>&1 < /dev/null &
fi
TP=$!
until grep -q "training start\|STOPPED" "$LOGS/f4_train.out" 2>/dev/null; do sleep 5; done
sleep 60
release; say "F4 training $(grep -q 'training start' "$LOGS/f4_train.out" && echo started || echo "did NOT start: $(grep STOPPED "$LOGS/f4_train.out" | tail -1 | cut -c1-200)"); evaluation hold released"
wait $TP
