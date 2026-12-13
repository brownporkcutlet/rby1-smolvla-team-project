#!/usr/bin/env bash
# H6 gate 2, one simulator at a time (oom_score_adj 1000), after the rendering guard of this boot has finished:
#  0) default switch: T2 seed 0 equals the baseline demonstration bit for bit
#  1) tolerance map: bite depth 3 mm and 12 mm, grasp point shifted across the rim (x) by -2,-1,+1,+2 cm and in
#     height by -1,-0.5,+0.5,+1 cm (18 cells): is the bowl still in the hand at the end of the carry?
#  2) full demonstrations at 12 mm, seeds 0, 17, 42 (grid video of each attempt)
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h6; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check
mkdir -p "$L"
say() { echo "$(date '+%F %T') [H6-test] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
gate() { n=0; while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|_prob[e].py' > /dev/null; do (( n++ % 20 == 0 )) && say "waits: MemAvailable $(avail_mib) MiB or another simulator of mine"; sleep 30; done; }
B=$(cat /proc/sys/kernel/random/boot_id)
until [[ -f $M/render_guard_finished_${B:0:8} ]]; do sleep 30; done
[[ $(cat "$M/render_ok_T2" 2>/dev/null) == "$B "* ]] || { say "T2 rendering not verified in this boot: stop"; exit 1; }
cd ~/lightwheel_rby1_transfer
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || { say "oracle.py has uncommitted changes: commit first"; exit 1; }
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD)"
unset ORACLE_T2_GRASP_DEPTH
if [[ ! -f $C/T2_default/oracle_raw/oracle_summary.json ]]; then
  gate; choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T2 --num-demos 1 --max-attempts 1 --seed-start 0 --output "$C/T2_default/oracle" < /dev/null >> "$L/check_T2_default.log" 2>&1
fi
say "0) default: $(python "$S/h2_tools.py" compare "$C/T2_default/oracle_raw" 0 ~/datasets/vla_lab/T2/oracle_raw_meta 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-400)"
CELLS=""
for d in 0.003 0.012; do for c in "0,0" "-0.02,0" "-0.01,0" "0.01,0" "0.02,0" "0,-0.01" "0,-0.005" "0,0.005" "0,0.01"; do CELLS+="$d,$c;"; done; done
gate; say "1) tolerance map: 18 cells"
choom -n 1000 -- ./run_python.sh "$S/t2_rim_probe.py" --cells "$CELLS" --out "$EXP/T2_rim_probe/map1" < /dev/null >> "$L/probe_map1.log" 2>&1
say "1) probe ended: $(grep -c '^PROBE' "$L/probe_map1.log") cells written"
touch "$M/h6_map1_done"
for s in 0 17 42; do
  if [[ ! -f $C/T2_depth12_s$s/oracle_raw/oracle_summary.json ]]; then
    gate; ORACLE_T2_GRASP_DEPTH=0.012 choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T2 --num-demos 1 --max-attempts 1 --seed-start "$s" \
        --output "$C/T2_depth12_s$s/oracle" --video-all "$C/T2_depth12_s$s/video" --video-camera grid < /dev/null >> "$L/test_depth12_s$s.log" 2>&1
  fi
  say "2) depth 12 mm seed $s: $(python "$S/h6_demo_check.py" "$C/T2_depth12_s$s/oracle_raw" "$s" 2>&1 | tail -1 | cut -c1-600)"
done
touch "$M/h6_gate2_done"
