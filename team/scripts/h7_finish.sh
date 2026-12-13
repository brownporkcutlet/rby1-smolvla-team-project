#!/usr/bin/env bash
# Writes the H7 gate-2 table as soon as the H7 model's T3 evaluation has finished (records only).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; L=$RUNS/logs/h7; M=$RUNS/logs/markers
until [[ -f $RUNS/eval_diagH7_r1/T3/summary.json || -f $M/h7_gate2_stopped ]]; do sleep 60; done
[[ -f $RUNS/eval_diagH7_r1/T3/summary.json ]] || exit 1
nice -n 10 python "$RUNS/scripts/h7_eval_table.py" eval_diagS0_r1 eval_diagH7_r1 > "$L/gate2_table_raw.txt" 2> "$L/gate2_table.err"
grep -v '^RAW' "$L/gate2_table_raw.txt" > "$L/gate2_table.md"
echo "$(date '+%F %T') [H7-gate2] table written: $(tail -1 "$L/gate2_table.md")" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
touch "$M/h7_gate2_table_done"
