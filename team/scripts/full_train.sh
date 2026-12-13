#!/usr/bin/env bash
# One full training from lerobot/smolvla_base with the baseline settings (25,000 steps, batch 16, seed 1000, checkpoints/last),
# plus what the condition changes. Only the last checkpoint is saved (disk). The one-simulator hold (markers/train_pending) is
# set and released by this script itself, also when it fails.
#   setsid nohup bash full_train.sh NAME DATASET_ROOT CAP_GB "STAGE1 TASKS" [extra lerobot args ...] > logs/NAME_train.out 2>&1 < /dev/null &
#   TRAIN_PY=<wrapper> and other environment variables (e.g. FK_LOSS_WEIGHT) are passed on to the training process.
set -u
NAME=$1; DATA=$2; CAP=$3; STAGE1=$4; shift 4
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; OUT=$RUNS/smolvla_$NAME; LOG=$LOGS/train_$NAME.log
REPO=~/lightwheel_rby1_transfer; TRAIN_PY=${TRAIN_PY:-$REPO/vla_lab/scripts/train_smolvla.py}
say() { echo "$(date '+%F %T') [$NAME] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
# CHAIN_HOLD=1: a chain of back-to-back trainings owns the one-simulator hold (it sets markers/train_pending and releases it itself),
# so that no second simulator slips in between two trainings.
release() { [[ -n ${CHAIN_HOLD:-} ]] && return; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/train_${NAME}_stopped"; release; exit 1; }
trap release EXIT
gpu() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }
nev() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }   # anchored: only real python processes, never a shell whose text mentions the file
cd "$REPO"
[[ -f $DATA/meta/info.json ]] || stop "dataset $DATA not found"
[[ -e $OUT ]] && stop "$OUT already exists; not touching it"
STEPS=${STEPS:-25000}   # training amount; the LR schedule (cosine decay) is stretched to the same number of steps, warm-up unchanged
MIN_DISK_GIB=${MIN_DISK_GIB:-22}   # a training writes about 2 GB (last checkpoint only); the limit for stopping and reporting is 20 GiB
(( $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) >= MIN_DISK_GIB )) || stop "disk free below $MIN_DISK_GIB GiB before the training"
touch "$M/train_pending"
say "full training queued (pid $$): data $DATA, steps $STEPS, cap $CAP GB, wrapper $(basename "$TRAIN_PY"), extra: $* ${FK_LOSS_WEIGHT:+FK_LOSS_WEIGHT=$FK_LOSS_WEIGHT}"
n=0
while (( $(nev) > 1 )) || (( $(gpu) > 6500 )) || pgrep -f '^[^ ]*python[^ ]* .*(train_smolvla|train_screen)\.py' > /dev/null; do
  (( n++ % 20 == 0 )) && say "training waits: evaluation simulators $(nev) (max 1), GPU used $(gpu) MiB (limit 6500)"; sleep 30
done
say "training start (GPU used before $(gpu) MiB, evaluation simulators $(nev))"
t0=$(date +%s)
python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_${NAME}.csv" -- \
  ./run_python.sh "$TRAIN_PY" --max-vram-gb "$CAP" -- \
    --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --policy.scheduler_decay_steps="$STEPS" \
    --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root="$DATA" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 --steps="$STEPS" --save_freq="$STEPS" --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
    --output_dir="$OUT" "$@" < /dev/null > "$LOG" 2>&1
rc=$?; mins=$(( ($(date +%s)-t0)/60 ))
grep -q 'End of training' "$LOG" || stop "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|out of memory|Traceback' "$LOG" | tail -1 | cut -c1-240)"
say "training done in ${mins} min: $(grep -E '^PEAK' "$LOG" | tail -1) | $(grep -E '^VRAM ' "$LOG" | tail -1 | cut -c1-220) | learnable $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$LOG" | tail -1) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOG" | tail -1 | cut -c1-80)"
touch "$M/train_${NAME}_done"
# stage-1 evaluations go into the job list by priority, not at its head: before the first job that matches STAGE1_BEFORE
# (an extended regex of lower-priority jobs; default: the F1b and third-round jobs), or at the end if nothing matches
JOBLINES=(); for T in $STAGE1; do JOBLINES+=("eval_${NAME}_r1 $T"); done
python3 "$RUNS/scripts/queue_insert.py" "$LOGS/eval_jobs.txt" "${STAGE1_BEFORE:-^(eval_f1b_r1|eval_baseline_r3|eval_combo_r3) }" "${JOBLINES[@]}" > /dev/null
say "stage-1 evaluations queued by priority (not first): $STAGE1; one-simulator hold released"
