#!/usr/bin/env bash
# margin2 gate H9b: T2 tolerance map with the READY (tilted) hand at bite depths 6 mm and 8 mm (9 cells each, seed 0),
# after the H11 further settings; second simulator next to the demo700 T9 collector, no evaluation simulator running.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/margin2; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
say() { echo "$(date '+%F %T') [m2-gate] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
until [[ -f $M/m2_gate_c_done ]] && ! pgrep -f 'eval_smolvl[a].py --task' > /dev/null; do sleep 30; done
while (( $(avail_mib) < 9000 )); do sleep 20; done
say "H9b map start (pid $$): READY hand, depths 6 and 8 mm"
CELLS=""; for d in 0.006 0.008; do for c in "0,0" "-0.02,0" "-0.01,0" "0.01,0" "0.02,0" "0,-0.01" "0,-0.005" "0,0.005" "0,0.01"; do CELLS+="$d,$c;"; done; done
[[ -f $EXP/T2_rim_probe/map_ready68/summary.jsonl ]] || choom -n 1000 -- ./run_python.sh "$S/t2_rim_probe.py" --cells "$CELLS" --out "$EXP/T2_rim_probe/map_ready68" < /dev/null >> "$L/h9b_map.log" 2>&1
python "$S/t2_probe_table.py" "$EXP/T2_rim_probe/map_ready68" > "$L/h9b_map.txt" 2>&1
say "H9b map: $(grep -E '^depth' "$L/h9b_map.txt" | tr '\n' ' ' | cut -c1-500)"
touch "$M/m2_gate_d_done"
