#!/usr/bin/env bash
# H7 gate 1, one simulator of mine at a time (oom_score_adj 1000):
#  0) switch off: T3 seed 0 equals the baseline demonstration bit for bit
#  1) ORACLE_RECOVER_TASKS=T3: seeds 0..4 (grid video of each attempt), checked with h7_demo_check.py
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h7; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check
mkdir -p "$L"
say() { echo "$(date '+%F %T') [H7-gate1] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
gate() { n=0; while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|_prob[e].py' > /dev/null; do (( n++ % 20 == 0 )) && say "waits: MemAvailable $(avail_mib) MiB or another simulator of mine"; sleep 30; done; }
B=$(cat /proc/sys/kernel/random/boot_id)
[[ $(cat "$M/render_ok_T3" 2>/dev/null) == "$B "* ]] || { say "T3 rendering not verified in this boot: stop"; exit 1; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || { say "not on team-exp"; exit 1; }
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || { say "oracle.py has uncommitted changes: commit first"; exit 1; }
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD)"
unset ORACLE_RECOVER_TASKS
D=$C/T3_default_h7
if [[ ! -f $D/oracle_raw/oracle_summary.json ]]; then
  gate; choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T3 --num-demos 1 --max-attempts 1 --seed-start 0 --output "$D/oracle" < /dev/null >> "$L/check_T3_default.log" 2>&1
fi
say "0) switch off: $(python "$S/h2_tools.py" compare "$D/oracle_raw" 0 ~/datasets/vla_lab/T3/oracle_raw_meta 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-400)"
R=$C/T3_recover_s0-4
if [[ ! -f $R/oracle_raw/oracle_summary.json ]]; then
  gate; ORACLE_RECOVER_TASKS=T3 choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T3 --num-demos 5 --max-attempts 5 --seed-start 0 \
      --output "$R/oracle" --video-all "$R/video" --video-camera grid < /dev/null >> "$L/test_recover_s0-4.log" 2>&1
fi
python "$S/h7_demo_check.py" "$R" 0 1 2 3 4 > "$L/gate1_check.txt" 2>&1; rc=$?
while read -r line; do say "1) ${line:0:900}"; done < "$L/gate1_check.txt"
echo $rc > "$M/h7_gate1_rc"; touch "$M/h7_gate1_done"
say "gate 1 ended (check exit $rc)"
