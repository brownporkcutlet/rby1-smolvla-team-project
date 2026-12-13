#!/usr/bin/env bash
# H4 gates, one simulator at a time, each started with oom_score_adj 1000 (the kernel takes mine first):
#  0) default switch: T10 seed 0 must equal the baseline demonstration bit for bit
#  1) feasibility: full demonstrations with ORACLE_T10_GRASP_AXIS=y on seeds 0, 17, 42 (grid video of each attempt)
#  2) tolerance map: grasp phase only, both closing directions, grasp point shifted by +-1.5 / +-3 cm in x and y
#   setsid nohup bash ~/vla_lab_runs/scripts/h4_tests.sh > ~/vla_lab_runs/logs/h4/tests.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h4; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check
say() { echo "$(date '+%F %T') [H4-test] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
gate() { n=0; while (( $(avail_mib) < 9000 )) || pgrep -f 'collect_oracl[e].py|grasp_prob[e].py' > /dev/null; do (( n++ % 10 == 0 )) && say "waits: MemAvailable $(avail_mib) MiB (needs 9000)"; sleep 30; done; }
cd ~/lightwheel_rby1_transfer
say "start (pid $$)"
unset ORACLE_T10_GRASP_AXIS
if [[ ! -f $C/T10_default/oracle_raw/oracle_summary.json ]]; then
  gate; choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T10 --num-demos 1 --max-attempts 1 --seed-start 0 --output "$C/T10_default/oracle" < /dev/null >> "$L/check_T10_default.log" 2>&1
fi
say "0) default: $(python "$S/h2_tools.py" compare "$C/T10_default/oracle_raw" 0 ~/datasets/vla_lab/T10/oracle_raw_meta 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-400)"
for s in 0 17 42; do
  if [[ ! -f $C/T10_graspY_s$s/oracle_raw/oracle_summary.json ]]; then
    gate; ORACLE_T10_GRASP_AXIS=y choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T10 --num-demos 1 --max-attempts 1 --seed-start "$s" \
        --output "$C/T10_graspY_s$s/oracle" --video-all "$C/T10_graspY_s$s/video" --video-camera grid < /dev/null >> "$L/test1_graspY_s$s.log" 2>&1
  fi
  say "1) axis y seed $s: $(python "$S/h4_demo_check.py" "$C/T10_graspY_s$s/oracle_raw" "$s" 2>&1 | tail -1 | cut -c1-700)"
done
touch "$M/h4_test1_done"
CELLS=""
for ax in x y; do for c in "0,0" "0.015,0" "-0.015,0" "0.03,0" "-0.03,0" "0,0.015" "0,-0.015" "0,0.03" "0,-0.03"; do CELLS+="$ax,$c;"; done; done
gate; say "2) tolerance map: 18 cells"
choom -n 1000 -- ./run_python.sh "$S/t10_grasp_probe.py" --cells "$CELLS" --out "$EXP/T10_grasp_probe/map1" < /dev/null >> "$L/test2_probe_map1.log" 2>&1
say "2) probe ended: $(grep -c '^PROBE' "$L/test2_probe_map1.log") cells written"
touch "$M/h4_tests_done"
