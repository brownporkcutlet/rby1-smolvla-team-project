#!/usr/bin/env bash
# When both third rounds are complete and the results were rebuilt, keep a copy of the final tables in logs/.
RUNS=~/vla_lab_runs; M=$RUNS/logs/markers
until [[ -f $M/rebuilt_after_eval_baseline_r3 && -f $M/rebuilt_after_eval_combo_r3 ]]; do sleep 180; done
sleep 60
cp -p "$RUNS/submission/results/results_summary.md" "$RUNS/logs/final_results_3rounds.md"
echo "$(date '+%F %T') [results] both third rounds complete: logs/final_results_3rounds.md written ($(grep -E '^\| (baseline|combo) \| ' "$RUNS/logs/final_results_3rounds.md" | head -2 | awk -F'|' '{print $2 $NF}' | tr '\n' ';' | cut -c1-200))" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
touch "$M/final_results_3rounds_done"
