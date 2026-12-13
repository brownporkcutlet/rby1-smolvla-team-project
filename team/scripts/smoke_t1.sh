#!/usr/bin/env bash
# One T1 oracle demonstration (manual: 추가 설치 (7) 시험 수집) with RAM/VRAM logging.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
LOGS=~/vla_lab_runs/logs; S=~/vla_lab_runs/scripts
cd ~/lightwheel_rby1_transfer
bash "$S/sysmon.sh" "$LOGS/smoke_sysmon.csv" 2 & MON=$!
t0=$(date +%s)
./vla_lab/collect_oracle.sh --task T1 --num-demos 1 --seed-start 0 --output ~/datasets/vla_lab/_smoke/T1/oracle < /dev/null > "$LOGS/smoke_T1.log" 2>&1
rc=$?
t1=$(date +%s)
kill $MON 2>/dev/null
echo "exit=$rc wall=$((t1-t0))s"
grep -E '^\[T1\]|^SUMMARY|^Resuming|EULA|EOF when reading|Traceback|^Lightwheel USD' "$LOGS/smoke_T1.log" | cut -c1-600
bash "$S/sysmon_summary.sh" "$LOGS/smoke_sysmon.csv"
du -sh ~/datasets/vla_lab/_smoke/T1/oracle_raw 2>/dev/null
