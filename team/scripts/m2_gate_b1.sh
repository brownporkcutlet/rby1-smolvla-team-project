#!/usr/bin/env bash
# margin2 gate H10, exploration (T5): default check, then the door pull angle sweep (seed 0 each). Runs as the second simulator
# once session A is over and no evaluation simulator is running (NO_NEXT_EVAL holds the lane).
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/margin2; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check; BASE=~/datasets/vla_lab
say() { echo "$(date '+%F %T') [m2-gate] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
until [[ -f $M/m2_gate_a_done ]] && ! pgrep -f 'eval_smolvl[a].py --task' > /dev/null; do sleep 30; done
say "H10 exploration start (pid $$), oracle.py at $(git rev-parse --short HEAD)"
one() {   # name seed0 n [ENV=VAL ...]
  local name=$1 seed0=$2 n=$3; shift 3
  [[ -f $C/$name/oracle_raw/oracle_summary.json ]] && return 0
  while (( $(avail_mib) < 13000 )) || (( $(pgrep -fc 'collect_oracl[e].py --task T5') > 0 )); do sleep 20; done
  env "$@" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T5 --num-demos "$n" --max-attempts "$n" --seed-start "$seed0" --output "$C/$name/oracle" < /dev/null >> "$L/$name.log" 2>&1
}
one T5_default_m2 0 1 M2=1
say "H10 T5 default vs baseline seed 0: $(python "$S/h2_tools.py" compare "$C/T5_default_m2/oracle_raw" 0 "$BASE/T5/oracle_raw_meta" 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-330)"
for deg in 12 14 16 18; do
  one T5_pull$deg 0 1 ORACLE_T5_PULL_DEG=$deg
  say "H10 pull $deg deg: $(python "$S/m2_check.py" h10 "$C/T5_pull$deg" 2>&1 | head -1 | cut -c1-700)"
done
touch "$M/m2_gate_b1_done"; say "H10 exploration ended"
