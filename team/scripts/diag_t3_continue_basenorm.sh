#!/usr/bin/env bash
# DIAGNOSTIC model, never a submission (normalisation statistics = the baseline merge): continue the baseline model (checkpoints/last) on the 50 baseline T3
# demonstrations only, 3,000 steps, batch 16, seed 1000; checkpoints 1K / 2K / 3K -> ~/vla_lab_runs/diag_t3_continue.
# Learning-rate schedule: the script's default schedule fitted to 3,000 steps (warm-up 120 steps to 1e-4, cosine decay
# to 2.5e-6 at step 3,000; the baseline uses 1,000 / 25,000 with the same peak and floor). No simulator evaluation:
# only the offline tracking tables (scripts/offline_tracking.py) at each checkpoint.
# Starts when every eval_combo_r1 task has been dispatched and one evaluation slot is free; keeps one slot for itself.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; OUTD=$RUNS/diag_t3_continue_basenorm
export HF_HUB_OFFLINE=1
say() { echo "$(date '+%F %T') [diag-t3-basenorm] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/diag_t3_basenorm_stopped"; mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null; exit 1; }
gpu() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }   # 99999 = nvidia-smi failed: never start
cd ~/lightwheel_rby1_transfer
[[ -e $OUTD ]] && stop "$OUTD already exists; not touching it"
say "queued (pid $$): waits until every eval_combo_r1 task has been started"
while grep -q '^eval_combo_r1 ' "$LOGS/eval_jobs.txt"; do sleep 30; done
touch "$M/train_pending"
n=0
while (( $(pgrep -fc 'eval_smolvl[a].py --task' || true) > 1 )) || (( $(gpu) > 8900 )) || pgrep -f 'train_smolvl[a].py' > /dev/null; do
  (( n++ % 20 == 0 )) && say "waits for a free slot: evaluation simulators $(pgrep -fc 'eval_smolvl[a].py --task' || true), GPU used $(gpu) MiB"
  sleep 30
done
say "training start: baseline last -> T3 baseline 50 only, 3,000 steps"
t0=$(date +%s)
choom -n 500 -- python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_diag_t3_continue_basenorm.csv" -- \
  ./run_python.sh vla_lab/scripts/train_smolvla.py --max-vram-gb 7.0 -- \
    --policy.path="$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model" --policy.device=cuda --policy.push_to_hub=false \
    --policy.scheduler_decay_steps=3000 --policy.scheduler_warmup_steps=120 \
    --dataset.repo_id=local/RBY1-T3-Oracle --dataset.root="$HOME/datasets/vla_lab_exp/T3_base50_mergedstats/oracle" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 --steps=3000 --save_freq=1000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
    --output_dir="$OUTD" < /dev/null > "$LOGS/train_diag_t3_continue_basenorm.log" 2>&1
rc=$?; mins=$(( ($(date +%s)-t0)/60 ))
mv "$M/train_pending" "$M/train_pending_released" 2>/dev/null
grep -q 'End of training' "$LOGS/train_diag_t3_continue_basenorm.log" || stop "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_diag_t3_continue_basenorm.log" | tail -1 | cut -c1-200)"
say "training done in ${mins} min: $(grep -E '^PEAK' "$LOGS/train_diag_t3_continue_basenorm.log" | tail -1) | lr/loss lines: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+ grdn:[0-9.]+ lr:[0-9.e-]+' "$LOGS/train_diag_t3_continue_basenorm.log" | sed -n '1p;10p;20p;$p' | tr '\n' ';' | cut -c1-400)"
OT_CKPTS="basenorm_1K=$OUTD/checkpoints/001000,basenorm_2K=$OUTD/checkpoints/002000,basenorm_3K=$OUTD/checkpoints/003000" nice -n 19 python "$RUNS/scripts/offline_tracking.py" run > "$LOGS/diag_t3_basenorm_offline_run.log" 2>&1
OT_CKPTS="base_25K=$RUNS/smolvla_t1_t10/checkpoints/last,basenorm_1K=$OUTD/checkpoints/001000,basenorm_2K=$OUTD/checkpoints/002000,basenorm_3K=$OUTD/checkpoints/003000" nice -n 19 python "$RUNS/scripts/offline_tracking.py" table 2>/dev/null | grep -v Warn > "$LOGS/diag_t3_continue_basenorm_tables.txt"
say "offline tables written: $(grep -c '^| basenorm_' "$LOGS/diag_t3_continue_basenorm_tables.txt") rows in diag_t3_continue_basenorm_tables.txt"
touch "$M/diag_t3_basenorm_done"
