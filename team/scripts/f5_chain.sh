#!/usr/bin/env bash
# Three trainings back to back, so the GPU is never idle (rules fixed in logs/predictions_resume_1207.md, "결정과 사전 기록 5"):
#   F5   = F3 setting (VLM trained + hand-position loss, lambda 15.369), combo 500 demonstrations, 50,000 steps (training amount x2)
#   F6   = same setting, 700 demonstrations (demo700), 50,000 steps
#   M3F3 = same setting, M3 demonstrations (T1, T2, T5 replaced), 25,000 steps
# Order after F5: F4's stage 1 passed (T2+T3+T9+T10 >= 86, the F3 sum) -> F6 then M3F3; otherwise M3F3 then F6.
# The chain owns the one-simulator hold (markers/train_pending) for its whole life and releases it at its end, also on failure.
#   setsid nohup bash ~/vla_lab_runs/scripts/f5_chain.sh > ~/vla_lab_runs/logs/f5_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
COMBO=$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55; D700=$EXP/merged/RBY1-T1-T10-demo700; DM3=$EXP/merged/RBY1-T1-T10-m3
LOWER='^(eval_m3_r1|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '
say() { echo "$(date '+%F %T') [f5-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
release() { [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; }
trap release EXIT
touch "$M/train_pending"
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/$1/$2/summary.json"; }
all4() { [[ -f $RUNS/$1/T2/summary.json && -f $RUNS/$1/T3/summary.json && -f $RUNS/$1/T9/summary.json && -f $RUNS/$1/T10/summary.json ]]; }

train() {   # name data table steps "stage-1 tasks" ref-tag min-sum "rest tasks"
  local name=$1 data=$2 table=$3 steps=$4 s1=$5 ref=$6 min=$7 rest=$8
  [[ -f $table ]] || { say "STOPPED before $name: $table is missing"; echo "no Jacobian table" > "$M/train_${name}_stopped"; return 1; }
  touch "$M/train_pending"
  CHAIN_HOLD=1 STEPS=$steps MIN_DISK_GIB=15 STAGE1_BEFORE="$LOWER" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$table \
    bash "$S/full_train.sh" "$name" "$data" 9.5 "$s1" --policy.train_expert_only=false > "$LOGS/${name}_train.out" 2>&1 < /dev/null
  local rc=$?
  if [[ -f $M/train_${name}_done ]]; then
    LOWER="$LOWER" setsid nohup bash "$S/stage_finish.sh" "$name" "$s1" "$ref" "$min" "$rest" > "$LOGS/${name}_stage_finish.out" 2>&1 < /dev/null &
    say "$name training finished; its stage-1 evaluations ($s1) are queued"
  else
    say "$name training did NOT finish (rc $rc): $(grep STOPPED "$LOGS/${name}_train.out" | tail -1 | cut -c1-200)"
  fi
}

# F4's stage-1 verdict, in the background: when its four tasks exist, pass -> its other six tasks are queued (ahead of M3's)
(
  until all4 eval_f4_r1; do sleep 60; done
  SUM=$(( $(succ eval_f4_r1 T2) + $(succ eval_f4_r1 T3) + $(succ eval_f4_r1 T9) + $(succ eval_f4_r1 T10) ))
  REF=$(( $(succ eval_f3_r1 T2) + $(succ eval_f3_r1 T3) + $(succ eval_f3_r1 T9) + $(succ eval_f3_r1 T10) ))
  if (( SUM >= 86 && SUM >= REF )); then
    python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" "$LOWER" "eval_f4_r1 T4" "eval_f4_r1 T7" "eval_f4_r1 T1" "eval_f4_r1 T8" "eval_f4_r1 T5" "eval_f4_r1 T6" > /dev/null
    echo "pass $SUM" > "$LOGS/f4_verdict.txt"; say "F4 stage 1: four-task sum $SUM (line 86, F3 $REF): PASSED; its other six tasks are queued"
  else
    echo "fail $SUM" > "$LOGS/f4_verdict.txt"; say "F4 stage 1: four-task sum $SUM (line 86, F3 $REF): not passed"
  fi
) &

say "start (pid $$): F5 = F3 setting, combo 500 demonstrations, 50,000 steps"
train f5 "$COMBO" "$LOGS/f1/fk_table_combo.npz" 50000 "T3 T10 T2 T9" eval_f3_r1 86 "T4 T7 T1 T8 T5 T6"

# order of the next two: by F4's verdict; if it is still missing, wait up to 3 hours, then treat it as not passed
n=0; until [[ -f $LOGS/f4_verdict.txt ]] || (( n++ >= 360 )); do sleep 30; done
V=$(cut -d' ' -f1 "$LOGS/f4_verdict.txt" 2>/dev/null || echo missing)
f6()   { train f6   "$D700" "$LOGS/f1/fk_table_demo700.npz" 50000 "T3 T10 T2 T9" eval_f4_r1 86 "T4 T7 T1 T8 T5 T6"; }
m3f3() { train m3f3 "$DM3"  "$LOGS/f1/fk_table_m3.npz"      25000 "T1 T2 T5"     eval_f3_r1 120 "T3 T10 T9 T4 T7 T8 T6"; }
if [[ $V == pass ]]; then say "F4 verdict: $(cat "$LOGS/f4_verdict.txt") -> F6 (700 demonstrations, 50,000 steps) first, then M3F3"; f6; m3f3
else say "F4 verdict: $(cat "$LOGS/f4_verdict.txt" 2>/dev/null || echo missing) -> M3F3 (M3 demonstrations, F3 setting) first, then F6"; m3f3; f6; fi
say "chain ends; one-simulator hold released"
