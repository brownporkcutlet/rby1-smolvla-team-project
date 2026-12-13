#!/usr/bin/env bash
# When a third evaluation round is complete, rebuild the result tables, figures and the page (local files only; nothing is published).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; M=$RUNS/logs/markers; SUB=$RUNS/submission
for tag in eval_baseline_r3 eval_combo_r3; do
  ( until [[ -f $M/${tag}_done ]]; do sleep 120; done
    flock "$SUB/.rebuild.lock" bash -c "nice -n 19 python $SUB/build_results.py > $SUB/results/build.log 2>&1 && nice -n 19 python $SUB/make_figures.py >> $SUB/results/build.log 2>&1 && nice -n 19 python $SUB/build_page.py >> $SUB/results/build.log 2>&1; echo \$? > $M/rebuilt_after_${tag}"
    echo "$(date '+%F %T') [rebuild] results, figures and page rebuilt after $tag (exit $(cat $M/rebuilt_after_${tag}))" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log" ) &
done
wait
