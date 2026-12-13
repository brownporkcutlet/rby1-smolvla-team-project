#!/usr/bin/env bash
# The evaluation slot is kept free for the combined model's T4 / T7 (top of the job list): no new evaluation is
# started until the combined training has ended, then the dispatcher is released.
R=~/vla_lab_runs; M=$R/logs/markers
until [[ -f $M/combo_train_done || -f $M/combo_stopped ]]; do sleep 5; done
rm -f "$R/NO_NEXT_EVAL"
echo "$(date '+%F %T') [jobs] NO_NEXT_EVAL released (combined training ended)" >> "$R/logs/baseline_pipeline.log"
