#!/usr/bin/env bash
# Takes over from f5_chain.sh (coordinator's adjustments 2026-12-09 19:16 and 19:18: stage-1 lines F5 >= 92, F7 >= 126; rules in logs/predictions_resume_1207.md, "결정과 사전 기록 5 수정"):
#   F5 (already training: F3 setting, combo 500 demonstrations, 50,000 steps)
#   -> F7 = F3 setting, M3 demonstrations (T1, T2, T5 replaced), 25,000 steps
#   -> F8 = F3 setting, combo demonstrations with the H12 T9 set (deeper closing push), 25,000 steps, if the H12 gate passed
#      (waits at most 90 min for the merged set when the collection is still running; coordinator 2026-12-09 19:20)
#   -> F6 = F3 setting, 700 demonstrations, 50,000 steps ONLY IF F4's stage 1 passed (T2+T3+T9+T10 >= 86 = F3's sum)
#      AND F5's stage-1 sum is above F3's 86. Otherwise no further training: two evaluation simulators.
# The one-simulator hold (markers/train_pending) is held while F5/F7 train, released after F7, and taken again only for F6.
#   setsid nohup bash ~/vla_lab_runs/scripts/f7_chain3.sh > ~/vla_lab_runs/logs/f7_chain3.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
D700=$EXP/merged/RBY1-T1-T10-demo700; DM3=$EXP/merged/RBY1-T1-T10-m3
LOW='^(eval_f3_r3|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '      # jobs of lower priority than a candidate's stage-1 / remaining tasks
say() { echo "$(date '+%F %T') [f7-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
release() { [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; }
trap release EXIT
touch "$M/train_pending"
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/$1/$2/summary.json"; }
all4() { [[ -f $RUNS/$1/T2/summary.json && -f $RUNS/$1/T3/summary.json && -f $RUNS/$1/T9/summary.json && -f $RUNS/$1/T10/summary.json ]]; }
sum4() { echo $(( $(succ "$1" T2) + $(succ "$1" T3) + $(succ "$1" T9) + $(succ "$1" T10) )); }
finisher() {   # name "stage-1 tasks" ref-tag min-sum "rest tasks"
  LOWER="$LOW" setsid nohup bash "$S/stage_finish.sh" "$1" "$2" "$3" "$4" "$5" > "$LOGS/${1}_stage_finish.out" 2>&1 < /dev/null &
}
train() {   # name data table steps "stage-1 tasks" ref-tag min-sum "rest tasks"
  local name=$1 data=$2 table=$3 steps=$4 s1=$5 ref=$6 min=$7 rest=$8
  [[ -f $table ]] || { say "STOPPED before $name: $table is missing"; echo "no Jacobian table" > "$M/train_${name}_stopped"; return 1; }
  touch "$M/train_pending"
  CHAIN_HOLD=1 STEPS=$steps MIN_DISK_GIB=15 STAGE1_BEFORE="$LOW" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$table \
    bash "$S/full_train.sh" "$name" "$data" 9.5 "$s1" --policy.train_expert_only=false > "$LOGS/${name}_train.out" 2>&1 < /dev/null
  local rc=$?
  if [[ -f $M/train_${name}_done ]]; then finisher "$name" "$s1" "$ref" "$min" "$rest"; say "$name training finished; its stage-1 evaluations ($s1) are queued"
  else say "$name training did NOT finish (rc $rc): $(grep STOPPED "$LOGS/${name}_train.out" | tail -1 | cut -c1-200)"; fi
}

# F4's stage-1 verdict, in the background
(
  until all4 eval_f4_r1; do sleep 60; done
  SUM=$(sum4 eval_f4_r1); REF=$(sum4 eval_f3_r1)
  if (( SUM >= 86 && SUM >= REF )); then echo "pass $SUM" > "$LOGS/f4_verdict.txt"; else echo "fail $SUM" > "$LOGS/f4_verdict.txt"; fi
  say "F4 stage 1: four-task sum $SUM (line 86, F3 $REF): $(cut -d' ' -f1 "$LOGS/f4_verdict.txt")"
) &

say "start (pid $$): waits for the running F5 training, then F7 (M3 demonstrations, F3 setting, 25,000 steps)"
until [[ -f $M/train_f5_done || -f $M/train_f5_stopped ]] && ! pgrep -f '^bash [^ ]*full_train\.sh f5 ' > /dev/null; do sleep 20; done
if [[ -f $M/train_f5_done ]]; then finisher f5 "T3 T10 T2 T9" eval_f3_r1 92 "T4 T7 T1 T8 T5 T6"; say "F5 training finished; its stage-1 evaluations are queued"
else say "F5 training did NOT finish: $(cat "$M/train_f5_stopped" 2>/dev/null | cut -c1-200)"; fi

train f7 "$DM3" "$LOGS/f1/fk_table_m3.npz" 25000 "T1 T2 T5" eval_f3_r1 126 "T3 T10 T9 T4 T7 T8 T6"

# after F7: F4's other six tasks if it passed, then the third F3 round; both behind the candidates' stage-1 jobs
if [[ $(cut -d' ' -f1 "$LOGS/f4_verdict.txt" 2>/dev/null) == pass ]]; then
  python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" '^(eval_f1b_r1|eval_baseline_r3|eval_combo_r3) ' "eval_f4_r1 T4" "eval_f4_r1 T7" "eval_f4_r1 T1" "eval_f4_r1 T8" "eval_f4_r1 T5" "eval_f4_r1 T6" > /dev/null
  say "F4 passed stage 1: its other six tasks are queued"
fi
python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" '^(eval_f1b_r1|eval_baseline_r3|eval_combo_r3) ' "eval_f3_r3 T3" "eval_f3_r3 T10" "eval_f3_r3 T2" "eval_f3_r3 T9" "eval_f3_r3 T7" "eval_f3_r3 T1" "eval_f3_r3 T4" "eval_f3_r3 T8" "eval_f3_r3 T5" "eval_f3_r3 T6" > /dev/null
# F8: only if the H12 oracle gate passed; its merged set (a) may still be in the making
H12A=$EXP/merged/RBY1-T1-T10-h12a
n=0; until [[ -f $M/h12_a_ready || -f $M/h12_gate_failed || -f $M/h12_stopped ]] || (( n++ >= 180 )); do
  (( n % 20 == 1 )) && say "F8 waits for the H12 merged set (gate: $(cat "$M/h12_gate_pass" 2>/dev/null || echo 'no verdict yet'))"; sleep 30
done
if [[ -f $M/h12_a_ready ]]; then
  say "F8 = F3 setting on the combo demonstrations with the H12 T9 set (ORACLE_T9_PUSH_EXTRA=$(cat "$M/h12_gate_pass"))"
  train f8 "$H12A" "$LOGS/f1/fk_table_h12a.npz" 25000 "T9" eval_f3_r1 23 "T3 T10 T2 T7 T1 T4 T8 T5 T6"
else
  say "F8 is NOT trained: H12 set not ready ($(ls "$M" | grep -E '^h12_' | tr '\n' ' '))"
fi
release; say "F7/F8 done: third F3 round queued; one-simulator hold released (two simulators) until the F6 decision"

# F6 only if F4 passed AND F5's stage-1 sum is above F3's; the decision waits for F5's stage 1 (deadline 2026-12-11 20:00)
DEADLINE=$(date -d '2026-12-11 20:00' +%s)
until { [[ -f $M/f5_stage1_done || -f $M/train_f5_stopped ]] && [[ -f $LOGS/f4_verdict.txt ]]; } || (( $(date +%s) > DEADLINE )); do sleep 60; done
F4V=$(cut -d' ' -f1 "$LOGS/f4_verdict.txt" 2>/dev/null || echo missing); F5S=-1; all4 eval_f5_r1 && F5S=$(sum4 eval_f5_r1); F3S=$(sum4 eval_f3_r1)
if [[ $F4V == pass ]] && (( F5S > F3S )); then
  say "F6 decision: F4 $(cat "$LOGS/f4_verdict.txt"), F5 stage-1 sum $F5S > F3 $F3S -> F6 (700 demonstrations, 50,000 steps) starts when one simulator is left"
  train f6 "$D700" "$LOGS/f1/fk_table_demo700.npz" 50000 "T3 T10 T2 T9" eval_f4_r1 86 "T4 T7 T1 T8 T5 T6"
else
  say "F6 decision: F4 $(cat "$LOGS/f4_verdict.txt" 2>/dev/null || echo missing), F5 stage-1 sum $F5S (F3 $F3S) -> F6 is NOT trained"
fi
say "chain ends"
