#!/usr/bin/env bash
# Writes the [B] tables as soon as the n_action_steps 10 evaluation of the H7 model has finished (records only).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; L=$RUNS/logs/h7; M=$RUNS/logs/markers; S=$RUNS/scripts
until [[ -f $RUNS/eval_diagH7n10_r1/T3/summary.json ]]; do sleep 60; done
nice -n 10 python "$S/h7_eval_table.py" eval_diagS0_r1 eval_diagH7n10_r1 2> "$L/n10_table.err" | grep -v '^RAW' > "$L/n10_table.md"
nice -n 10 python "$S/h7_eval_table.py" eval_diagH7_r1 eval_diagH7n10_r1 2>> "$L/n10_table.err" | grep -v '^RAW' > "$L/n10_vs_n50_table.md"
nice -n 10 python "$S/h7_course.py" eval_diagS0_r1 eval_diagH7_r1 eval_diagH7n10_r1 2>> "$L/n10_table.err" | grep -v Warn > "$L/n10_course.md"
echo "$(date '+%F %T') [H7-B] tables written: $(tail -1 "$L/n10_table.md")" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
touch "$M/h7_n10_table_done"
