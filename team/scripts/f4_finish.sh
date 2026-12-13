#!/usr/bin/env bash
# Writes the F4 stage-1 table when its four evaluations have finished, and again when the reference model's four tasks are complete.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; M=$RUNS/logs/markers
all4() { [[ -f $RUNS/$1/T2/summary.json && -f $RUNS/$1/T3/summary.json && -f $RUNS/$1/T9/summary.json && -f $RUNS/$1/T10/summary.json ]]; }
until all4 eval_f4_r1; do sleep 120; done
write() {
  nice -n 10 python "$RUNS/scripts/f4_stage1.py" > "$RUNS/logs/f4_stage1.md" 2> "$RUNS/logs/f4_stage1.err"
  echo "$(date '+%F %T') [f4] stage-1 table written: $(tail -1 "$RUNS/logs/f4_stage1.md")" | tee -a "$RUNS/logs/exp_pipeline.log" >> "$RUNS/logs/baseline_pipeline.log"
}
write; touch "$M/f4_stage1_done"
ref=eval_f2vlm_r1; grep -q '^f3' "$RUNS/logs/f4_setting.txt" 2>/dev/null && ref=eval_f3_r1
if ! all4 "$ref"; then
  until all4 "$ref"; do sleep 120; done
  write; touch "$M/f4_stage1_final"
fi
