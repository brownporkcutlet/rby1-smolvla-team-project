#!/usr/bin/env bash
# Combined model: T4 from H2 (pull 0.20 m) + T7 from H3 (grasp DY +0.055, pull 0.200, return move), other 8 tasks baseline.
# Merge (baseline order) -> summary -> training with the baseline settings. No collection. Nothing is deleted.
#   setsid nohup bash ~/vla_lab_runs/scripts/combo_train.sh > ~/vla_lab_runs/logs/combo_train.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
BASE=~/datasets/vla_lab; EXP=~/datasets/vla_lab_exp
say() { echo "$(date '+%F %T') [combo] $*" | tee -a "$LOGS/combo_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/combo_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/combo_stopped"; mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null; exit 1; }
touch "$M/train_pending"     # the evaluation dispatcher keeps one simulator while this exists
cd ~/lightwheel_rby1_transfer
MERGED=$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55
TRAIN=$RUNS/smolvla_t4pull20_t7grasp55
say "start (pid $$)"
if [[ ! -e $MERGED ]]; then
  ./run_python.sh vla_lab/scripts/merge_datasets.py \
      --inputs "$BASE/T1/oracle" "$BASE/T2/oracle" "$BASE/T3/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$BASE/T10/oracle" \
      --output "$MERGED" < /dev/null > "$LOGS/combo_merge.log" 2>&1
  line=$(grep -E '^MERGED .* 500 episodes, .* 10 tasks' "$LOGS/combo_merge.log" | tail -1)
  [[ -n $line ]] || stop "merge without a 'MERGED ... 500 episodes ... 10 tasks' line (see combo_merge.log)"
  say "$line"
fi
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED" < /dev/null > "$LOGS/dataset_summary_combo.txt" 2>&1
say "summary: $(grep -E '^T4 ' "$LOGS/dataset_summary_combo.txt" | tr -s ' ') | $(grep -E '^T7 ' "$LOGS/dataset_summary_combo.txt" | tr -s ' ') | $(grep '^total' "$LOGS/dataset_summary_combo.txt")"
grep -q '^total: 500 episodes' "$LOGS/dataset_summary_combo.txt" || stop "summary does not show 500 episodes"
[[ -e $TRAIN ]] && stop "$TRAIN already exists; not touching it"
# start only when at most one evaluation simulator is left and the GPU has room for the training
n=0
while (( $(pgrep -fc 'eval_smolvl[a].py --task' || true) > 1 )) || (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) > 8500 )); do
  (( n++ % 10 == 0 )) && say "training waits: simulators $(pgrep -fc 'eval_smolvl[a].py --task' || true), GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
  sleep 30
done
say "training start (dataset $MERGED)"
t0=$(date +%s)
VLA_DATASET_ROOT=$MERGED python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_t4pull20_t7grasp55.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$TRAIN" < /dev/null > "$LOGS/train_t4pull20_t7grasp55.log" 2>&1
rc=$?
mins=$(( ($(date +%s)-t0)/60 ))
grep -q 'End of training' "$LOGS/train_t4pull20_t7grasp55.log" || stop "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_t4pull20_t7grasp55.log" | tail -1 | cut -c1-200)"
say "training done in ${mins} min: $(grep -E '^PEAK' "$LOGS/train_t4pull20_t7grasp55.log" | tail -1) | $(grep -E '^VRAM ' "$LOGS/train_t4pull20_t7grasp55.log" | tail -1 | cut -c1-200) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOGS/train_t4pull20_t7grasp55.log" | tail -1 | cut -c1-80)"
touch "$M/combo_train_done"; mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null
