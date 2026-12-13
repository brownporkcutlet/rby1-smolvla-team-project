#!/usr/bin/env bash
# margin2 gate H11, further settings (T9, seed 0 each; the best one then on seeds 0..4 by hand). Runs after the H10 exploration,
# as the second simulator next to the demo700 T9 collector, only with >= 13 GiB of free memory.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/margin2; M=$LOGS/markers; S=$RUNS/scripts; C=~/datasets/vla_lab_exp/_check
say() { echo "$(date '+%F %T') [m2-gate] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
until [[ -f $M/m2_gate_b1_done ]] && ! pgrep -f 'eval_smolvl[a].py --task' > /dev/null; do sleep 30; done
say "H11 further settings start (pid $$)"
one() {   # name [ENV=VAL ...]
  local name=$1; shift
  [[ -f $C/$name/oracle_raw/oracle_summary.json ]] && return 0
  while (( $(avail_mib) < 13000 )) || (( $(pgrep -fc 'collect_oracl[e].py --task T9 --num-demos 1 ') > 0 )); do sleep 20; done
  env "$@" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T9 --num-demos 1 --max-attempts 1 --seed-start 0 --output "$C/$name/oracle" --video-all "$C/$name/video" --video-camera grid < /dev/null >> "$L/$name.log" 2>&1
  say "H11 $name ($*): $(python "$S/m2_check.py" h11 "$C/$name" 2>&1 | head -1 | cut -c1-800)"
}
one T9_close_b ORACLE_T9_BACK_FIRST=0.03
one T9_close_c ORACLE_T9_PUSH_EXTRA=0.02
one T9_close_d ORACLE_T9_PUSH_EXTRA=0.02 ORACLE_T9_BACK_FIRST=0.03
touch "$M/m2_gate_c_done"; say "H11 further settings ended"
