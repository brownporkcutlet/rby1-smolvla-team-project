#!/usr/bin/env bash
# Run once after the PC has been rebooted (driver upgrade of 2026-12-05): checks the GPU, then restarts the detached
# pipelines that the reboot ended. Nothing is deleted; markers are renamed, not removed.
#   bash ~/vla_lab_runs/scripts/after_reboot.sh
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
say() { echo "$(date '+%F %T') [reboot] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
v=$(nvidia-smi --query-gpu=driver_version,memory.used --format=csv,noheader 2>&1 | head -1)
[[ $v =~ ^[0-9]+\.[0-9]+ ]] || { say "nvidia-smi still fails ($v): nothing started"; exit 1; }
say "nvidia-smi works: driver/used = $v; kernel module $(sed -n 1p /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
pgrep -f 'eval_jobs[34].sh|diag_t3_continu[e].sh|eval_smolvl[a].py|train_smolvl[a].py' > /dev/null && { say "pipelines are already running: nothing started"; exit 1; }
[[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"
if ! pgrep -f 'systemd-inhibi[t]' > /dev/null; then
  setsid nohup systemd-inhibit --what=idle:sleep --who=vla_lab --why="RB-Y1 evaluations" --mode=block sleep infinity > /dev/null 2>&1 < /dev/null &
  echo $! > "$LOGS/inhibit.pid"; say "sleep inhibitor started (pid $!)"
fi
cd "$RUNS"
[[ -f $M/diag_t3_done || -e $RUNS/diag_t3_continue ]] || { setsid nohup bash scripts/diag_t3_continue.sh > logs/diag_t3_continue.out 2>&1 < /dev/null & sleep 5; say "diagnostic continued training queued (it takes one slot)"; }
[[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"
setsid nohup bash scripts/eval_jobs4.sh > logs/eval_jobs4.out 2>&1 < /dev/null &
sleep 3; say "evaluation dispatcher v4 started (pid $(pgrep -f 'eval_jobs[4].sh' | head -1)); $(grep -c . "$LOGS/eval_jobs.txt") jobs in the list"
