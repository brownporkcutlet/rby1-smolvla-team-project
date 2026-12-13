#!/usr/bin/env bash
# H7 gate 1, second pass after the waiting rule was corrected (61a0c30 -> next commit): default bit-identity again and
# seeds 0..4 again with the switch (only seed 0, the one late arrival, is expected to change).
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h7; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check
say() { echo "$(date '+%F %T') [H7-gate1b] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
gate() { while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|_prob[e].py' > /dev/null; do sleep 30; done; }
cd ~/lightwheel_rby1_transfer
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || { say "oracle.py has uncommitted changes"; exit 1; }
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD)"
unset ORACLE_RECOVER_TASKS
D=$C/T3_default_h7b
gate; choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T3 --num-demos 1 --max-attempts 1 --seed-start 0 --output "$D/oracle" < /dev/null >> "$L/check_T3_default_b.log" 2>&1
say "0) switch off: $(python "$S/h2_tools.py" compare "$D/oracle_raw" 0 ~/datasets/vla_lab/T3/oracle_raw_meta 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-400)"
R=$C/T3_recover_s0-4_b
gate; ORACLE_RECOVER_TASKS=T3 choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T3 --num-demos 5 --max-attempts 5 --seed-start 0 \
    --output "$R/oracle" --video-all "$R/video" --video-camera grid < /dev/null >> "$L/test_recover_s0-4_b.log" 2>&1
python "$S/h7_demo_check.py" "$R" 0 1 2 3 4 > "$L/gate1b_check.txt" 2>&1; rc=$?
while read -r line; do say "1) ${line:0:900}"; done < "$L/gate1b_check.txt"
echo $rc > "$M/h7_gate1b_rc"; touch "$M/h7_gate1b_done"
say "gate 1 (second pass) ended (check exit $rc)"
