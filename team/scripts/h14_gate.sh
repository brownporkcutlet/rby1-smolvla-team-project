#!/usr/bin/env bash
# H14 gate (prepared 2026-12-12, NOT started until the coordinator says so): T3 and T10 demonstrations whose top-down grasps start
# their descent at a fixed frame (ORACLE_GRASP_TOP_DESCEND_AT; T3 "39" -> close near frame 66 and release near 228..240, T10 "48,398" -> closes near 75 and 425, releases near 225 and 573), seeds 0..9 each, then h14_gate.py.
# Holds new evaluations (NO_NEXT_EVAL) after the running one ends, releases the hold at the end, also on failure.
# Values can be overridden: T3_AT=.. T10_AT=.. (if a close frame lands outside 15..30 mod 50, shift the value and run again in a fresh folder).
#   setsid nohup bash ~/vla_lab_runs/scripts/h14_gate.sh > ~/vla_lab_runs/logs/h14_gate.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h14; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
T3_AT=${T3_AT:-39}; T10_AT=${T10_AT:-48,398}; TAGX=${TAGX:-gate}
mkdir -p "$L"
say() { echo "$(date '+%F %T') [h14] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/h14_stopped"; exit 1; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
render_ok() { [[ $(cat "$M/render_ok_$1" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" ]]; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
grep -q ORACLE_GRASP_TOP_DESCEND_AT vla_lab/scripts/oracle.py || stop "oracle.py has no H14 switch"
render_ok T3 && render_ok T10 || stop "cameras of T3 / T10 are not verified for this boot"
(( $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) >= 16 )) || stop "disk free below 16 GiB (20 raw demonstrations are about 6 GB)"
for T in T3 T10; do [[ -e $EXP/${T}_h14_$TAGX ]] && stop "$EXP/${T}_h14_$TAGX exists: not touching it"; done
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD); T3 descent at frame $T3_AT, T10 at $T10_AT; waits for the running evaluation to end"
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
while pgrep -f '^[^ ]*python[^ ]* [^ ]*(eval_smolvla\.py --task|collect_oracle\.py|grasp_probe\.py)' > /dev/null; do sleep 20; done
RC=0
for T in T3 T10; do
  AT=$T3_AT; [[ $T == T10 ]] && AT=$T10_AT
  while (( $(avail_mib) < 10000 )); do sleep 30; done
  say "gate $T: ORACLE_GRASP_TOP_DESCEND_AT=$AT, seeds 0..9"
  env ORACLE_GRASP_TOP_DESCEND_AT="$AT" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$T" --num-demos 10 --max-attempts 10 --seed-start 0 --output "$EXP/${T}_h14_$TAGX/oracle" < /dev/null >> "$L/collect_${T}_$TAGX.log" 2>&1
  python "$S/h14_gate.py" "$EXP/${T}_h14_$TAGX" "$T" 10 > "$L/gate_${T}_$TAGX.md" 2> "$L/gate_${T}_$TAGX.err"; rc=$?; (( rc )) && RC=1
  say "gate $T: $(tail -1 "$L/gate_${T}_$TAGX.md") | $(grep -E '^닫기 명령' "$L/gate_${T}_$TAGX.md" | tail -1 | cut -c1-160)"
done
release
(( RC == 0 )) && { touch "$M/h14_gate_pass"; say "H14 gate PASSED for T3 and T10; evaluation hold released (collection is a separate decision)"; } \
              || { touch "$M/h14_gate_failed"; say "H14 gate NOT passed (see logs/h14/gate_*.md); evaluation hold released"; }
