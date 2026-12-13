#!/usr/bin/env bash
# Merge + train one experiment model with the baseline training settings (seed 1000, 25,000 steps, batch 16).
#   setsid nohup bash exp_train.sh NAME EXPECTED_EPISODES AFTER_MARKER INPUT... > logs/<NAME>_train.out 2>&1 < /dev/null &
# NAME -> merged dataset ~/datasets/vla_lab_exp/merged/RBY1-T1-T10-<NAME>, model ~/vla_lab_runs/smolvla_<NAME>,
# log logs/train_<NAME>.log, VRAM csv vram_train_<NAME>.csv. INPUT... are the per-task datasets in merge order.
# Waits for every INPUT's validation, then merges; trains only after markers/AFTER_MARKER exists, no other
# training is running, at most one evaluation simulator is left and the GPU has room. Nothing is deleted.
set -u
NAME=$1; EXPECT=$2; AFTER=$3; shift 3
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; EXP=~/datasets/vla_lab_exp
MERGED=$EXP/merged/RBY1-T1-T10-$NAME; TRAIN=$RUNS/smolvla_$NAME
say() { echo "$(date '+%F %T') [$NAME] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/train_${NAME}_stopped"; rm -f "$M/train_pending_$NAME"; exit 1; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
cd ~/lightwheel_rby1_transfer
say "train pipeline start (pid $$): waits for the inputs, then for markers/$AFTER"
for d in "$@"; do
  n=0
  nm=$(basename "$(dirname "$d")")
  # a baseline input is ready as it is; an input collected by exp_collect.sh only once that script marked it done
  until [[ -f $d/meta/info.json && ( $d == $HOME/datasets/vla_lab/T* || -f $M/collect_${nm}_done || ( -f $(dirname "$d")/validation.json && ! -f $LOGS/${nm}_collect.log ) ) ]]; do
    [[ -f $M/collect_${nm}_stopped ]] && stop "input $(dirname "$d") stopped during collection"
    (( n++ % 30 == 0 )) && say "waiting for input $d"
    sleep 60
  done
done
if [[ ! -e $MERGED ]]; then
  ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "$@" --output "$MERGED" < /dev/null > "$LOGS/${NAME}_merge.log" 2>&1
  line=$(grep -E "^MERGED .* $EXPECT episodes, .* 10 tasks" "$LOGS/${NAME}_merge.log" | tail -1)
  [[ -n $line ]] || stop "merge without a 'MERGED ... $EXPECT episodes ... 10 tasks' line (see ${NAME}_merge.log)"
  say "$line"
fi
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED" < /dev/null > "$LOGS/dataset_summary_${NAME}.txt" 2>&1
say "summary: $(grep '^total' "$LOGS/dataset_summary_${NAME}.txt")"
grep -q "^total: $EXPECT episodes" "$LOGS/dataset_summary_${NAME}.txt" || stop "summary does not show $EXPECT episodes"
[[ -e $TRAIN ]] && stop "$TRAIN already exists; not touching it"
n=0
until [[ -f $M/$AFTER ]] && ! pgrep -f 'train_smolvl[a].py' > /dev/null; do
  (( n++ % 60 == 0 )) && say "training waits for markers/$AFTER and for the running training to end"
  sleep 30
done
touch "$M/train_pending"     # the evaluation dispatcher keeps one simulator while this exists
n=0
while (( $(pgrep -fc 'eval_smolvl[a].py --task' || true) > 1 )) || (( $(gpu) > 8500 )) || pgrep -f 'train_smolvl[a].py' > /dev/null; do
  (( n++ % 10 == 0 )) && say "training waits: evaluation simulators $(pgrep -fc 'eval_smolvl[a].py --task' || true), GPU used $(gpu) MiB"
  sleep 30
done
say "training start (dataset $MERGED)"
t0=$(date +%s)
VLA_DATASET_ROOT=$MERGED python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_${NAME}.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$TRAIN" < /dev/null > "$LOGS/train_${NAME}.log" 2>&1
rc=$?
mins=$(( ($(date +%s)-t0)/60 ))
if ! grep -q 'End of training' "$LOGS/train_${NAME}.log"; then
  mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null
  stop "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_${NAME}.log" | tail -1 | cut -c1-200)"
fi
say "training done in ${mins} min: $(grep -E '^PEAK' "$LOGS/train_${NAME}.log" | tail -1) | $(grep -E '^VRAM ' "$LOGS/train_${NAME}.log" | tail -1 | cut -c1-200) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOGS/train_${NAME}.log" | tail -1 | cut -c1-80)"
touch "$M/train_${NAME}_done"
# release the one-simulator mode only if no other training pipeline of mine is about to start
mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null
