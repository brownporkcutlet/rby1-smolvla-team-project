#!/usr/bin/env bash
# F6 by the coordinator's rule of 2026-12-10 14:30 (plan 52-6; recorded in logs/predictions_resume_1207.md, "9"), replacing the F6 part
# of f7_chain3.sh (which judged F6's stage 1 against the old line 86):
#   when the F9 training has ended:
#     - F5's four stage-1 tasks (T2 T3 T9 T10) all done   -> F6 starts if their sum > F3's sum (86);
#     - some not done yet                                 -> F6 starts at once if the finished ones sum to >= F3's same tasks + 6;
#       otherwise it waits for all four and applies the first rule.
#   F6 = 700 demonstrations, F3 setting, 50,000 steps (one factor vs F4: training amount; one factor vs F5: demonstrations).
#   Stage 1 (T3 T10 T2 T9): sum >= max(F4, F5) + 6 -> the other six tasks are evaluated.
# The one-simulator hold is kept from F9's end to F6's start, so that no second evaluation slips in between the two trainings.
#   setsid nohup bash ~/vla_lab_runs/scripts/f6_chain.sh > ~/vla_lab_runs/logs/f6_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
D700=$EXP/merged/RBY1-T1-T10-demo700; TABLE=$LOGS/f1/fk_table_demo700.npz; TASKS="T2 T3 T9 T10"
LOW='^(eval_f7_r1|eval_f3_r[0-9]|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '   # F6's jobs go behind F9's stage 1, before F7's stage 1
say() { echo "$(date '+%F %T') [f6-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" "$RUNS/$1/$2/summary.json"; }
have() { [[ -f $RUNS/$1/$2/summary.json ]]; }
sums() {   # prints "<F5 sum> <F3 sum over the same tasks> <number of finished F5 tasks>"
  local a=0 b=0 n=0 T; for T in $TASKS; do if have eval_f5_r1 "$T"; then a=$((a + $(succ eval_f5_r1 "$T"))); b=$((b + $(succ eval_f3_r1 "$T"))); n=$((n + 1)); fi; done; echo "$a $b $n"
}
HOLD=0
release() { (( HOLD )) || return; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; HOLD=0; }
trap release EXIT
[[ $(cut -d' ' -f1 "$LOGS/f4_verdict.txt" 2>/dev/null) == pass ]] || { say "F4 did not pass stage 1: F6 is NOT trained"; exit 0; }
say "start (pid $$): waits for the end of the F9 training"
until [[ -f $M/train_f9_done || -f $M/train_f9_stopped || -f $M/d800_stopped ]]; do sleep 2; done
while pgrep -f '^bash [^ ]*full_train\.sh f9 ' > /dev/null; do sleep 1; done
touch "$M/train_pending"; echo 1 > "$RUNS/MAX_EVAL_LANES"; HOLD=1      # hold one simulator until the decision
read -r A B N <<< "$(sums)"
if (( N == 4 )); then GO=$(( A > B )); WHY="all four tasks done: F5 $A vs F3 $B (rule: above)"
else GO=$(( N > 0 && A >= B + 6 )); WHY="$N of 4 tasks done: F5 $A vs F3 $B on the same tasks (rule: +6 or more)"; fi
if (( ! GO )) && (( N < 4 )); then
  say "F6 decision at F9's end: $WHY -> not yet; hold released, waiting for all four F5 tasks"
  release
  until [[ $(sums | cut -d' ' -f3) == 4 ]]; do sleep 60; done
  read -r A B N <<< "$(sums)"; GO=$(( A > B )); WHY="all four tasks done: F5 $A vs F3 $B (rule: above)"
  (( GO )) && { touch "$M/train_pending"; HOLD=1; }
fi
if (( ! GO )); then say "F6 decision: $WHY -> F6 is NOT trained"; exit 0; fi
say "F6 decision: $WHY -> F6 (700 demonstrations, F3 setting, 50,000 steps) starts when one simulator is left"
[[ -f $TABLE ]] || { say "STOPPED: $TABLE is missing"; exit 1; }
HOLD=0   # full_train.sh owns the hold from here (it sets it again and releases it when it ends)
STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE="$LOW" TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f6 "$D700" 9.5 "T3 T10 T2 T9" --policy.train_expert_only=false > "$LOGS/f6_train.out" 2>&1 < /dev/null
if [[ ! -f $M/train_f6_done ]]; then say "F6 training did NOT finish: $(grep STOPPED "$LOGS/f6_train.out" | tail -1 | cut -c1-200)"; exit 1; fi
say "F6 training finished; its stage-1 evaluations (T3 T10 T2 T9) are queued; the line needs F5's four tasks"
until [[ $(sums | cut -d' ' -f3) == 4 ]]; do sleep 60; done
F5S=$(sums | cut -d' ' -f1); F4S=$(( $(succ eval_f4_r1 T2) + $(succ eval_f4_r1 T3) + $(succ eval_f4_r1 T9) + $(succ eval_f4_r1 T10) ))
if (( F5S > F4S )); then REF=eval_f5_r1; HI=$F5S; else REF=eval_f4_r1; HI=$F4S; fi
(( F5S <= $(sums | cut -d' ' -f2) )) && say "NOTE: F5's four-task sum $F5S is not above F3's: F6 was started early by the relaxed rule"
say "F6 stage-1 line: T2 + T3 + T9 + T10 >= $((HI + 6)) (F4 $F4S, F5 $F5S; the higher plus 6)"
LOWER="$LOW" bash "$S/stage_finish.sh" f6 "T3 T10 T2 T9" "$REF" "$((HI + 6))" "T4 T7 T1 T8 T5 T6" > "$LOGS/f6_stage_finish.out" 2>&1 < /dev/null
say "chain ends"
