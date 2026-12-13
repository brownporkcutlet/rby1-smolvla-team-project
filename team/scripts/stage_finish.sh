#!/usr/bin/env bash
# Waits for a model's stage-1 evaluations, writes its table, and queues its remaining tasks when the rule fixed beforehand is met.
#   setsid nohup bash stage_finish.sh NAME "STAGE1 TASKS" REF_TAG MIN_SUM "REST TASKS" > logs/NAME_stage_finish.out 2>&1 < /dev/null &
# The remaining tasks go right after the model's own stage-1 jobs: before the first job matching LOWER (default: M3, F1b, third rounds).
set -u
NAME=$1; TASKS=$2; REF=$3; MIN=$4; REST=$5
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; TAG=eval_${NAME}_r1
LOWER=${LOWER:-'^(eval_m3_r1|eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '}
say() { echo "$(date '+%F %T') [$NAME] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
alldone() { local T; for T in $TASKS; do [[ -f $RUNS/$TAG/$T/summary.json ]] || return 1; done; }
until alldone; do sleep 60; done
nice -n 10 python "$S/stage_table.py" "$NAME" "$TASKS" "$REF" "$MIN" > "$LOGS/${NAME}_stage1.md" 2> "$LOGS/${NAME}_stage1.err"
V=$(tail -1 "$LOGS/${NAME}_stage1.md"); say "stage-1 table written: $V"
if [[ $V == *"→ 통과" ]]; then
  L=(); for T in $REST; do L+=("$TAG $T"); done
  python3 "$S/queue_insert.py" "$LOGS/eval_jobs.txt" "$LOWER" "${L[@]}" > /dev/null
  say "stage 1 passed: remaining tasks queued ($REST)"; touch "$M/${NAME}_stage1_passed"
else
  say "stage 1 not passed: remaining tasks are not evaluated"; touch "$M/${NAME}_stage1_failed"
fi
touch "$M/${NAME}_stage1_done"
