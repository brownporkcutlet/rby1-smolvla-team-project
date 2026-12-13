#!/usr/bin/env bash
# Writes the stage-1 table of each full-training condition when its T3 and T10 evaluations have finished (records only).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; M=$RUNS/logs/markers
for name in "$@"; do
  ( until [[ -f $RUNS/eval_${name}_r1/T3/summary.json && -f $RUNS/eval_${name}_r1/T10/summary.json ]]; do sleep 120; done
    nice -n 10 python "$RUNS/scripts/stage1_f.py" "$name" > "$RUNS/logs/${name}_stage1.md" 2> "$RUNS/logs/${name}_stage1.err"
    echo "$(date '+%F %T') [$name] stage-1 table written: $(tail -1 "$RUNS/logs/${name}_stage1.md")" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
    touch "$M/${name}_stage1_done" ) &
done
wait
