#!/usr/bin/env bash
# margin2 gates, session A (in my own simulator slot, between the T2 and the T9 collection of demo700):
#   T9 default check (before the T9 collection uses the new oracle.py), H8 (T1), H11 (T9), H9 part a (T2 seeds) and part b (tolerance map).
# While it runs, a sentinel process named like a probe keeps exp_collect.sh from starting the next collector in a gap.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/margin2; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; C=$EXP/_check; BASE=~/datasets/vla_lab
mkdir -p "$L"
say() { echo "$(date '+%F %T') [m2-gate] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
wait_mem() { while (( $(avail_mib) < ${1:-8000} )); do sleep 20; done; }
cd ~/lightwheel_rby1_transfer
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || { say "oracle.py has uncommitted changes"; exit 1; }
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
# wait for the T2 collector of demo700 to exit, then hold my simulator slot
until grep -q "\[T2_extra50\] collection:" "$LOGS/exp_pipeline.log"; do sleep 10; done
( exec -a grasp_probe.py_m2_hold sleep 86400 ) & HOLD=$!
trap 'kill $HOLD 2>/dev/null' EXIT
while pgrep -f 'collect_oracl[e].py' > /dev/null; do sleep 5; done
say "session A start (pid $$), oracle.py at $(git rev-parse --short HEAD); my simulator slot is held"
one() {   # name task seed0 n [ENV=VAL ...] : collect n attempts into _check/<name>
  local name=$1 task=$2 seed0=$3 n=$4; shift 4
  [[ -f $C/$name/oracle_raw/oracle_summary.json ]] && return 0
  wait_mem 8000
  env "$@" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$task" --num-demos "$n" --max-attempts "$n" --seed-start "$seed0" --output "$C/$name/oracle" < /dev/null >> "$L/$name.log" 2>&1
}
ident() { python "$S/h2_tools.py" compare "$C/$1/oracle_raw" 0 "$BASE/$2/oracle_raw_meta" 0 2>&1 | grep -E 'RESULT|bit-identical' | tr '\n' ' ' | cut -c1-330; }
# 0) T9 default (the demo700 T9 collection will import this oracle.py)
one T9_default_m2 T9 0 1 M2=1; r=$(ident T9_default_m2 T9); say "T9 default vs baseline seed 0: $r"
[[ $r == *"bit-identical True"* && $r != *"bit-identical False"* ]] || { say "T9 DEFAULT NOT IDENTICAL: the T9 collection must not start"; echo "T9 default differs" > "$M/m2_t9_default_differs"; sleep 86400; }
# H8
one T1_default_m2 T1 0 1 M2=1; say "H8 T1 default vs baseline seed 0: $(ident T1_default_m2 T1)"
one T1_place_a T1 0 5 ORACLE_T1_PLACE_DX=0.035 ORACLE_T1_PLACE_DY=-0.009
python "$S/m2_check.py" h8 "$C/T1_place_a" > "$L/h8_a.txt" 2>&1; echo $? > "$M/m2_h8_a_rc"
while read -r line; do say "H8 a) ${line:0:700}"; done < "$L/h8_a.txt"
touch "$M/m2_h8_a_done"
# H11
one T9_close_a T9 0 5 ORACLE_T9_PUSH_EXTRA=0.03 ORACLE_T9_BACK_FIRST=0.03
python "$S/m2_check.py" h11 "$C/T9_close_a" > "$L/h11_a.txt" 2>&1; echo $? > "$M/m2_h11_a_rc"
while read -r line; do say "H11 a) ${line:0:800}"; done < "$L/h11_a.txt"
touch "$M/m2_h11_a_done"
# H9 a) seeds, b) tolerance map
one T2_default_m2 T2 0 1 M2=1; say "H9 T2 default vs baseline seed 0: $(ident T2_default_m2 T2)"
one T2_vert12 T2 0 5 ORACLE_T2_HAND=vertical ORACLE_T2_GRASP_DEPTH=0.012
python "$S/m2_check.py" h9 "$C/T2_vert12" > "$L/h9_a.txt" 2>&1; echo $? > "$M/m2_h9_a_rc"
while read -r line; do say "H9 a) ${line:0:800}"; done < "$L/h9_a.txt"
CELLS=""; for d in 0.012 0.008; do for c in "0,0" "-0.02,0" "-0.01,0" "0.01,0" "0.02,0" "0,-0.01" "0,-0.005" "0,0.005" "0,0.01"; do CELLS+="$d,$c;"; done; done
if [[ ! -f $EXP/T2_rim_probe/map_vertical/summary.jsonl ]]; then
  wait_mem 8000
  ORACLE_T2_HAND=vertical choom -n 1000 -- ./run_python.sh "$S/t2_rim_probe.py" --cells "$CELLS" --out "$EXP/T2_rim_probe/map_vertical" < /dev/null >> "$L/h9_map.log" 2>&1
fi
python "$S/t2_probe_table.py" "$EXP/T2_rim_probe/map_vertical" > "$L/h9_map.txt" 2>&1
say "H9 b) $(grep -E '^depth' "$L/h9_map.txt" | tr '\n' ' ' | cut -c1-500)"
touch "$M/m2_h9_done"
kill $HOLD 2>/dev/null
say "session A ended; my simulator slot is released (the T9 collection of demo700 can start)"
touch "$M/m2_gate_a_done"
