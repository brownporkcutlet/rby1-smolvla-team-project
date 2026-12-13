#!/usr/bin/env bash
# F15 pre-flight (b), the real thing: the alias model smolvla_f10hide (F10's weights + the normaliser that hides state columns 14, 15,
# written by f15_cpu_check.py) is run with the course's own evaluation command, unmodified, for ONE episode of T4.
# What the episode does is irrelevant (F10 was not trained for hidden columns); what counts is that the saved folder loads and runs.
# Takes the evaluation lane at an evaluation boundary (NO_NEXT_EVAL), runs, releases.
#   setsid nohup bash ~/vla_lab_runs/scripts/f15_evalpath_check.sh > ~/vla_lab_runs/logs/f15_evalpath_check.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; MODEL=$RUNS/smolvla_f10hide/checkpoints/last/pretrained_model; OUT=$RUNS/f15_evalpath_check
say() { echo "$(date '+%F %T') [f15-evalpath] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
n_eval() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
[[ -f $MODEL/model.safetensors && -f $M/f15_cpu_check_ok ]] || { say "STOPPED: alias model or the CPU check marker is missing"; exit 1; }
[[ -e $OUT ]] && mv "$OUT" "${OUT}_prev_$(date +%m%d_%H%M%S)"
say "start (pid $$): waits for the submit check to finish and for an evaluation boundary, then 1 episode of T4 with the unmodified command"
while pgrep -f 'submit_check\.sh' > /dev/null || [[ -f $RUNS/NO_NEXT_EVAL ]]; do sleep 5; done
touch "$RUNS/NO_NEXT_EVAL"; HELD=1
while (( $(n_eval) > 0 )); do sleep 15; done
sleep 10; (( $(n_eval) == 0 )) || { while (( $(n_eval) > 0 )); do sleep 15; done; }
(( $(gpu) + 5300 <= 15800 )) || { say "STOPPED: GPU used $(gpu) MiB, no room"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena; cd ~/lightwheel_rby1_transfer
t0=$(date +%s)
./vla_lab/eval_smolvla.sh --policy-path "$MODEL" --output "$OUT" --tasks T4 --episodes 1 > "$LOGS/f15_evalpath_check.log" 2>&1; rc=$?
release
if (( rc == 0 )) && [[ -f $OUT/T4/summary.json ]] && grep -q "^POLICY $MODEL loaded" "$LOGS/f15_evalpath_check.log" && ! grep -q 'Traceback' "$LOGS/f15_evalpath_check.log"; then
  touch "$M/f15_evalpath_ok"
  say "PASS in $(( ($(date +%s)-t0)/60 )) min: the saved folder runs with the unmodified evaluation command ($(grep -E '^\[T4\] episode' "$LOGS/f15_evalpath_check.log" | tail -1 | cut -c1-90))"
else
  echo "rc=$rc" > "$M/f15_evalpath_failed"
  say "FAILED rc=$rc: $(grep -E 'Traceback|Error' "$LOGS/f15_evalpath_check.log" | tail -2 | tr '\n' '|' | cut -c1-300)"
fi
