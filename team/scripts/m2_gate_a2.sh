#!/usr/bin/env bash
# margin2 H8, second setting (after session A, still in my simulator slot): T1 place target dx 0.036, dy -0.006, seeds 0..4.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/margin2; M=$LOGS/markers; S=$RUNS/scripts; C=~/datasets/vla_lab_exp/_check
say() { echo "$(date '+%F %T') [m2-gate] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
( exec -a grasp_probe.py_m2_hold2 sleep 86400 ) & HOLD=$!
trap 'kill $HOLD 2>/dev/null' EXIT
until [[ -f $M/m2_gate_a_done ]]; do sleep 5; done
while pgrep -f 'collect_oracl[e].py' > /dev/null; do sleep 3; done
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
ORACLE_T1_PLACE_DX=0.036 ORACLE_T1_PLACE_DY=-0.006 choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T1 --num-demos 5 --max-attempts 5 --seed-start 0 --output "$C/T1_place_b/oracle" < /dev/null >> "$L/T1_place_b.log" 2>&1
python "$S/m2_check.py" h8 "$C/T1_place_b" > "$L/h8_b.txt" 2>&1; echo $? > "$M/m2_h8_b_rc"
while read -r line; do say "H8 b) ${line:0:700}"; done < "$L/h8_b.txt"
kill $HOLD 2>/dev/null; touch "$M/m2_h8_b_done"; say "H8 second setting ended; simulator slot released"
