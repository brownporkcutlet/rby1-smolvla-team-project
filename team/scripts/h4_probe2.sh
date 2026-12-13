#!/usr/bin/env bash
# H4 second tolerance probe (after the T3 collection): finer shifts (2.25 cm) in both closing directions, and two
# grasp-depth variants (TCP 5 cm / 1.5 cm below the can top instead of 3 cm). One simulator, oom_score_adj 1000.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h4; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
say() { echo "$(date '+%F %T') [H4-test] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
until [[ -f $M/collect_T3_extra50_done || -f $M/collect_T3_extra50_stopped ]]; do sleep 30; done
n=0; while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|grasp_prob[e].py' > /dev/null; do (( n++ % 10 == 0 )) && say "probe 2 waits: MemAvailable $(avail_mib) MiB"; sleep 30; done
CELLS="x,0.0225,0;x,-0.0225,0;x,0,0.0225;x,0,-0.0225;y,0,0.0225;y,0,-0.0225;y,0.0225,0;y,-0.0225,0;"
for d in 0.05 0.015; do CELLS+="x,0.0225,0,$d;x,0,0.0225,$d;y,0,0.0225,$d;y,0.0225,0,$d;"; done
say "3) tolerance map 2: 16 cells (2.25 cm shifts; depth 5 cm and 1.5 cm variants)"
choom -n 1000 -- ./run_python.sh "$S/t10_grasp_probe.py" --cells "$CELLS" --out "$EXP/T10_grasp_probe/map2" < /dev/null >> "$L/test2_probe_map2.log" 2>&1
say "3) probe 2 ended: $(grep -c '^PROBE' "$L/test2_probe_map2.log") cells written"
touch "$M/h4_probe2_done"
