#!/usr/bin/env bash
# Baseline data: collect T1..T10 oracle demonstrations in order (manual defaults: 50 demos, seed 0..),
# and convert + validate each finished task in the background while the next task is collected.
# Nothing is deleted. Stops before the next task if free disk < MIN_FREE_GB.
#   setsid nohup bash ~/vla_lab_runs/scripts/baseline_collect.sh > ~/vla_lab_runs/logs/baseline_pipeline.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
REPO=~/lightwheel_rby1_transfer; LOGS=~/vla_lab_runs/logs; M=$LOGS/markers; DATA=~/datasets/vla_lab; S=~/vla_lab_runs/scripts
TASKS="${TASKS:-T1 T2 T3 T4 T5 T6 T7 T8 T9 T10}"
NUM_DEMOS="${NUM_DEMOS:-50}"; MIN_FREE_GB="${MIN_FREE_GB:-30}"; MIN_RAM_GB_FOR_EXPORT="${MIN_RAM_GB_FOR_EXPORT:-6}"
mkdir -p "$M"; cd "$REPO"
free_gb() { df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
avail_ram_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
say() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/baseline_pipeline.log"; }
saved_of() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "$DATA/$1/oracle_raw/oracle_summary.json" 2>/dev/null || echo 0; }

export_worker() {
  for T in $TASKS; do
    while [[ ! -f $M/collect_done_$T ]]; do
      [[ -f $M/collect_stopped ]] && { say "export: collection stopped before $T was collected; export worker ends"; return; }
      sleep 60
    done
    [[ -f $M/export_done_$T ]] && continue
    while [[ ! -f $M/collect_all_done && ! -f $M/collect_stopped && $(avail_ram_gb) -lt $MIN_RAM_GB_FOR_EXPORT ]]; do sleep 60; done
    say "export $T start (MemAvailable $(avail_ram_gb) GB, disk free $(free_gb) GB)"
    t0=$(date +%s)
    ./export_dataset.sh --output "$DATA/$T/oracle" --format rby1 --validate < /dev/null >> "$LOGS/export_$T.log" 2>&1
    rc=$?
    v=$(python - "$DATA/$T/validation.json" "$(saved_of $T)" <<'PY' 2>&1
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = d.get("episodes") == int(sys.argv[2]) and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
    print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match", "max_raw_to_video_mse")}))
except Exception as e:
    print("INVALID", repr(e))
PY
)
    say "export $T end rc=$rc in $(( ($(date +%s)-t0)/60 )) min: $v"
    if [[ $rc -eq 0 && $v == VALID* ]]; then touch "$M/export_done_$T"; else touch "$M/export_failed_$T"; fi
  done
  say "export worker finished"
}

say "pipeline start: tasks [$TASKS], $NUM_DEMOS demos each, disk free $(free_gb) GB, MemAvailable $(avail_ram_gb) GB"
bash "$S/sysmon.sh" "$LOGS/baseline_sysmon.csv" 30 & MON=$!
export_worker & EXP=$!
for T in $TASKS; do
  [[ -f $M/collect_done_$T ]] && { say "collect $T already done, skipping"; continue; }
  fg=$(free_gb)
  if (( fg < MIN_FREE_GB )); then say "STOP before $T: disk free ${fg} GB < ${MIN_FREE_GB} GB"; touch "$M/collect_stopped"; break; fi
  say "collect $T start (disk free ${fg} GB, MemAvailable $(avail_ram_gb) GB)"
  t0=$(date +%s); saved=0
  for try in 1 2 3; do
    ./vla_lab/collect_oracle.sh --task "$T" --num-demos "$NUM_DEMOS" --seed-start 0 < /dev/null >> "$LOGS/collect_$T.log" 2>&1
    rc=$?; saved=$(saved_of "$T")
    (( saved >= NUM_DEMOS )) && break
    say "collect $T try $try ended rc=$rc with saved=$saved/$NUM_DEMOS; running the same command again (it resumes)"
    sleep 20
  done
  if (( saved >= NUM_DEMOS )); then
    touch "$M/collect_done_$T"
    say "collect $T done in $(( ($(date +%s)-t0)/60 )) min: $(grep '^SUMMARY' "$LOGS/collect_$T.log" | tail -1 | cut -c1-400)"
  else
    say "STOP: $T incomplete (saved=$saved/$NUM_DEMOS)"; touch "$M/collect_stopped"; break
  fi
done
[[ -f $M/collect_stopped ]] || { touch "$M/collect_all_done"; say "all collection done"; }
wait $EXP
kill $MON 2>/dev/null
say "pipeline end: disk free $(free_gb) GB; $(bash "$S/sysmon_summary.sh" "$LOGS/baseline_sysmon.csv")"
