#!/usr/bin/env bash
# Evaluation order of the coordinator's note 2026-12-10 15:31 (plan 52-7):
#   F5 T9 (running) -> F9 stage 1 (T1, T7) -> F8 T9 -> [F4 T7, T1: needed for F9's line, my addition] -> F6 stage 1 (T2, T3, T10, T9)
#   -> F5's other six -> F4's other tasks -> F7 stage 1 -> the rest (second note 15:31: F5's six before F4's).
# The trainers and finishers that are already running insert their jobs by older rules, so this only MOVES those lines when they
# appear (queue_move.py; nothing is added or removed, no evaluation is touched). Ends when the three groups are placed.
#   setsid nohup bash ~/vla_lab_runs/scripts/order_527.sh > ~/vla_lab_runs/logs/order_527.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; Q=$LOGS/eval_jobs.txt; MV="python3 $RUNS/scripts/queue_move.py"
say() { echo "$(date '+%F %T') [order] $*" | tee -a "$LOGS/exp_pipeline.log"; }
inq() { grep -qx "$1" "$Q"; }
D9=0; D6=0; D5=0; END=$(date -d '2026-12-12 12:00' +%s)
while (( !(D9 && D6 && D5) )) && (( $(date +%s) < END )); do
  if (( !D9 )) && { inq 'eval_f9_r1 T1' || inq 'eval_f9_r1 T7'; }; then
    sleep 3; a=$($MV "$Q" 'eval_f9_r1 T7' '.'); b=$($MV "$Q" 'eval_f9_r1 T1' '.'); D9=1; say "F9 stage 1 to the head of the list: T7 $a; T1 $b"
  fi
  if (( !D6 )) && inq 'eval_f6_r1 T9'; then
    sleep 3; r=""; for T in T2 T3 T10 T9; do r="$r $T:$($MV "$Q" "eval_f6_r1 $T" '^(eval_f4_r1 (T4|T8|T5|T6)|eval_f5_r1 |eval_f7_r1 )')"; done; D6=1; say "F6 stage 1 (T2 T3 T10 T9) before F4's other tasks:$r"
  fi
  if (( !D5 )) && inq 'eval_f5_r1 T6'; then
    sleep 3; r=""; for T in T4 T7 T1 T8 T5 T6; do r="$r $T:$($MV "$Q" "eval_f5_r1 $T" '^(eval_f4_r1 (T4|T8|T5|T6)$|eval_f7_r1 )')"; done; D5=1; say "F5's other six tasks before F4's other tasks:$r"
  fi
  [[ -f $M/train_f9_stopped ]] && D9=1; [[ -f $M/f5_stage1_failed ]] && D5=1
  [[ -f $M/train_f6_stopped ]] && D6=1; grep -q 'F6 is NOT trained' "$LOGS/f6_chain.out" 2>/dev/null && D6=1
  sleep 10
done
say "ends (F9 $D9, F6 $D6, F5 $D5)"
