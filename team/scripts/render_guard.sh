#!/usr/bin/env bash
# Once per boot and driver version: for every task, record one seed-0 oracle demonstration and compare its camera
# frames with the baseline data (render_guard.py). A task that passes gets markers/render_ok_<task> holding
# "<boot id> <driver version>"; the evaluation dispatcher starts a task only with a matching marker.
# The first simulator run of a scene after a driver change rendered the robot incompletely (2026-12-05), so a failed
# check is repeated up to two more times (the run itself warms the renderer caches). Nothing is deleted.
#   setsid nohup bash ~/vla_lab_runs/scripts/render_guard.sh [task ...] > ~/vla_lab_runs/logs/render_guard.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
BOOT=$(cat /proc/sys/kernel/random/boot_id); DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
[[ $DRV =~ ^[0-9]+\. ]] || { echo "nvidia-smi fails"; exit 1; }
TAGV="$BOOT $DRV"; OUT=~/datasets/vla_lab_exp/_check/render_${BOOT:0:8}
say() { echo "$(date '+%F %T') [render] $*" | tee -a "$LOGS/render_guard.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/render_guard.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
unset ORACLE_T4_PULL ORACLE_T7_GRASP_DY ORACLE_T7_GRASP_DZ ORACLE_T7_PULL ORACLE_T7_POST_DRAWER_RESET ORACLE_T10_GRASP_AXIS
cd ~/lightwheel_rby1_transfer
TASKS=("$@"); (( ${#TASKS[@]} )) || TASKS=(T7 T10 T3 T2 T9 T1 T8 T5 T6 T4)
say "start (pid $$): boot ${BOOT:0:8}, driver $DRV, tasks ${TASKS[*]}"
for T in "${TASKS[@]}"; do
  [[ $(cat "$M/render_ok_$T" 2>/dev/null) == "$TAGV" ]] && { say "$T already verified for this boot"; continue; }
  seed=$(python -c "import json,sys;print(next(json.loads(l)['seed'] for l in open(sys.argv[1]) if json.loads(l)['saved']))" ~/datasets/vla_lab/$T/oracle_raw_meta/oracle_attempts.jsonl)
  ok=0
  for try in 1 2 3; do
    while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|grasp_prob[e].py' > /dev/null; do sleep 20; done
    d=$OUT/${T}_try$try
    choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$T" --num-demos 1 --max-attempts 1 --seed-start "$seed" --output "$d/oracle" < /dev/null > "$LOGS/driver_check/render_${T}_try$try.log" 2>&1
    res=$(python "$S/render_guard.py" "$T" "$d/oracle_raw" 2>&1 | grep '^RENDER' | tail -1)
    say "try $try: ${res:-no result (see driver_check/render_${T}_try$try.log)}"
    if [[ $res == *": SAME;"* ]]; then ok=1; break; fi
  done
  if (( ok )); then echo "$TAGV" > "$M/render_ok_$T"; else say "$T NOT verified after 3 tries: its evaluations stay on hold"; echo "$T" >> "$M/render_guard_failed"; fi
done
say "done"
touch "$M/render_guard_finished_${BOOT:0:8}"
