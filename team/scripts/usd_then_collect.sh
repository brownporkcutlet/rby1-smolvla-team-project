#!/usr/bin/env bash
# Retry the Lightwheel USD download every 5 min until DEADLINE; once 16/16 are present run the
# T1 smoke collection, and only if it SAVED 1 demonstration start the baseline collection.
#   setsid nohup bash ~/vla_lab_runs/scripts/usd_then_collect.sh > ~/vla_lab_runs/logs/usd_then_collect.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
LOGS=~/vla_lab_runs/logs; S=~/vla_lab_runs/scripts; M=$LOGS/markers
DEADLINE=$(date -d "${DEADLINE:-2026-12-03 09:00:00}" +%s)
mkdir -p "$M"; cd ~/lightwheel_rby1_transfer
say() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/usd_then_collect.log"; }
usd_ok() { ./vla_lab/check_install.sh 2>/dev/null | grep -q '^\[OK\] Lightwheel USD 16/16'; }
i=0
say "watcher start (pid $$), retry every 5 min until $(date -d @"$DEADLINE" '+%F %T')"
until usd_ok; do
  i=$((i+1))
  ./vla_lab/fetch_assets.sh > "$LOGS/fetch_assets.log" 2>&1 < /dev/null
  rc=$?
  usd_ok && break
  echo "$(date '+%F %T') watcher try $i rc=$rc ok_lines=$(grep -c '^OK' "$LOGS/fetch_assets.log") $(grep -oE '[0-9]{3} <html>|[A-Za-z]+Error.*|ApiException: .*' "$LOGS/fetch_assets.log" | tail -1 | cut -c1-120)" >> "$LOGS/fetch_assets_retry.log"
  if (( $(date +%s) >= DEADLINE )); then say "GAVE UP: USD still missing at the deadline after $i tries"; touch "$M/usd_gave_up"; exit 1; fi
  sleep 300
done
say "USD 16/16 present after $i tries: $(du -sh ~/.cache/lightwheel_sdk | cut -f1)"
touch "$M/usd_ok"
say "smoke test start"
bash "$S/smoke_t1.sh" > "$LOGS/smoke_result.txt" 2>&1
say "smoke result: $(tr '\n' ' ' < "$LOGS/smoke_result.txt" | cut -c1-900)"
if grep -q '^\[T1\] attempt 1 seed 0: SAVED' "$LOGS/smoke_T1.log" && grep -q '^SUMMARY .*"saved": 1' "$LOGS/smoke_T1.log"; then
  touch "$M/smoke_ok"; say "smoke SAVED -> starting baseline collection"
  exec bash "$S/baseline_collect.sh" >> "$LOGS/baseline_pipeline.out" 2>&1
else
  touch "$M/smoke_failed"; say "smoke NOT saved -> baseline collection not started (see $LOGS/smoke_T1.log)"; exit 2
fi
