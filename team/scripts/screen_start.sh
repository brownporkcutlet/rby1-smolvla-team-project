#!/usr/bin/env bash
# Runs the S1 switch check as soon as one evaluation slot is free, then starts the screening chain if the check is OK.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/screen; S=$RUNS/scripts
say() { echo "$(date '+%F %T') [screen] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
gpu() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }
touch "$LOGS/markers/train_pending"
while (( $(pgrep -fc 'eval_smolvl[a].py --task' || true) > 1 )) || (( $(gpu) > 9200 )); do sleep 20; done
cd ~/lightwheel_rby1_transfer
choom -n 800 -- ./run_python.sh "$S/check_grasp_weight.py" "$L/grasp_window_combo.npz" > "$L/check_grasp_weight.log" 2>&1
say "S1 switch check: $(grep -E '^\(a\)|^\(b\)|^\(c\)|^RESULT|^batch' "$L/check_grasp_weight.log" | tr '\n' ' ' | cut -c1-500)"
grep -q '^RESULT OK' "$L/check_grasp_weight.log" || { say "S1 switch check FAILED: chain not started (see screen/check_grasp_weight.log)"; exit 1; }
exec bash "$S/screen_chain.sh"
