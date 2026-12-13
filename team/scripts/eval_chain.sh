#!/usr/bin/env bash
# Evaluations that follow baseline r1, one after another (each: 10 tasks x 50, videos kept, checkpoints/last):
#   1. eval_n10_r1      baseline model, --n-action-steps 10
#   2. eval_t4pull20_r1 H2 model (T4 demonstrations pulled further), default n_action_steps
#   3. eval_baseline_r2 baseline model, default
#   4. eval_n10_r2      baseline model, --n-action-steps 10
# To stop before the next evaluation starts: touch ~/vla_lab_runs/NO_NEXT_EVAL
#   setsid nohup bash ~/vla_lab_runs/scripts/eval_chain.sh > ~/vla_lab_runs/logs/eval_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
BASE=$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model
H2=$RUNS/smolvla_t4pull20/checkpoints/last/pretrained_model
say() { echo "$(date '+%F %T') [chain] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
run_eval() {   # tag policy n_action_steps(or "") [extra args...]
  local tag=$1 policy=$2 n=$3; shift 3
  [[ -f $RUNS/NO_NEXT_EVAL ]] && { say "NO_NEXT_EVAL exists: chain ends before $tag"; exit 0; }
  [[ -f $M/${tag}_done ]] && { say "$tag already done, skipping"; return 0; }
  say "$tag start"
  POLICY=$policy N_ACTION_STEPS=$n bash "$S/eval_sched.sh" "$RUNS/$tag" "$tag" "$@" >> "$LOGS/${tag}_sched.out" 2>&1
  [[ -f $M/${tag}_done ]] || { say "$tag did not finish (see ${tag}_sched.out); chain ends"; exit 1; }
}
say "start (pid $$): waiting for baseline r1 to be summarised"
until [[ -f $M/stage_eval_done ]]; do
  [[ -f $M/rebalance_stopped ]] && { say "baseline r1 stopped; chain ends"; exit 1; }
  sleep 30
done
run_eval eval_n10_r1 "$BASE" 10 --n-action-steps 10
while [[ $(cat "$M/h2_state" 2>/dev/null) == active ]]; do sleep 60; done
if [[ $(cat "$M/h2_state" 2>/dev/null) == done && -d $H2 ]]; then
  run_eval eval_t4pull20_r1 "$H2" ""
else
  say "eval_t4pull20_r1 skipped: H2 state is '$(cat "$M/h2_state" 2>/dev/null)'"
fi
run_eval eval_baseline_r2 "$BASE" ""
run_eval eval_n10_r2 "$BASE" 10 --n-action-steps 10
say "chain finished"
