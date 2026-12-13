#!/usr/bin/env bash
# Evaluations after eval_n10_r1 (which is already running under eval_sched.sh), one after another:
#   eval_t4pull20_r1  (H2 model, T4 first) -> eval_t7grasp55_r1 (H3 model, T7 first) -> eval_baseline_r2 -> eval_n10_r2
# Each: 10 tasks x 50, videos kept, checkpoints/last. To stop before the next one: touch ~/vla_lab_runs/NO_NEXT_EVAL
#   setsid nohup bash ~/vla_lab_runs/scripts/eval_chain2.sh > ~/vla_lab_runs/logs/eval_chain2.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
BASE=$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model
say() { echo "$(date '+%F %T') [chain2] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
run_eval() {   # tag policy n_action_steps(or "") order [extra args...]
  local tag=$1 policy=$2 n=$3 order=$4; shift 4
  [[ -f $RUNS/NO_NEXT_EVAL ]] && { say "NO_NEXT_EVAL exists: chain ends before $tag"; exit 0; }
  [[ -f $M/${tag}_done ]] && { say "$tag already done, skipping"; return 0; }
  say "$tag start"
  POLICY=$policy N_ACTION_STEPS=$n ORDER=$order bash "$S/eval_sched.sh" "$RUNS/$tag" "$tag" "$@" >> "$LOGS/${tag}_sched.out" 2>&1
  [[ -f $M/${tag}_done ]] || { say "$tag did not finish (see ${tag}_sched.out); chain ends"; exit 1; }
}
trained() { grep -q 'End of training' "$LOGS/train_$1.log" 2>/dev/null && [[ -d $RUNS/smolvla_$1/checkpoints/last/pretrained_model ]]; }
say "start (pid $$): waiting for eval_n10_r1"
until [[ -f $M/eval_n10_r1_done ]]; do
  [[ -f $M/eval_n10_r1_stopped ]] && { say "eval_n10_r1 stopped; chain ends"; exit 1; }
  sleep 30
done
# H2 model: wait while its pipeline is still producing it
until trained t4pull20 || [[ -f $M/h2_stopped ]]; do sleep 60; done
if trained t4pull20; then
  run_eval eval_t4pull20_r1 "$RUNS/smolvla_t4pull20/checkpoints/last/pretrained_model" "" "T4 T9 T10 T5 T7 T3 T2 T8 T1 T6"
else
  say "eval_t4pull20_r1 skipped: H2 stopped ($(cat "$M/h2_stopped" 2>/dev/null))"
fi
# H3 model: only if its pipeline was started; wait while it is still running
if [[ -f $M/h3_state ]]; then
  until trained t7grasp55 || [[ -f $M/h3_stopped ]]; do sleep 60; done
  if trained t7grasp55; then
    run_eval eval_t7grasp55_r1 "$RUNS/smolvla_t7grasp55/checkpoints/last/pretrained_model" "" "T7 T9 T10 T5 T3 T2 T8 T1 T4 T6"
  else
    say "eval_t7grasp55_r1 skipped: H3 stopped ($(cat "$M/h3_stopped" 2>/dev/null))"
  fi
else
  say "eval_t7grasp55_r1 skipped: the H3 pipeline was never started"
fi
run_eval eval_baseline_r2 "$BASE" "" "T9 T10 T5 T7 T3 T2 T8 T1 T4 T6"
run_eval eval_n10_r2 "$BASE" 10 "T9 T10 T5 T7 T3 T2 T8 T1 T4 T6" --n-action-steps 10
say "chain finished"
