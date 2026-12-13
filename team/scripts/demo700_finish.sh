#!/usr/bin/env bash
# Writes the demo700 stage-1 table when its four evaluations have finished (records only).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; M=$RUNS/logs/markers
until [[ -f $RUNS/eval_demo700_r1/T2/summary.json && -f $RUNS/eval_demo700_r1/T3/summary.json && -f $RUNS/eval_demo700_r1/T9/summary.json && -f $RUNS/eval_demo700_r1/T10/summary.json ]]; do sleep 120; done
nice -n 10 python "$RUNS/scripts/demo700_stage1.py" > "$RUNS/logs/demo700_stage1.md" 2> "$RUNS/logs/demo700_stage1.err"
echo "$(date '+%F %T') [demo700] stage-1 table written: $(tail -1 "$RUNS/logs/demo700_stage1.md")" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
touch "$M/demo700_stage1_done"
