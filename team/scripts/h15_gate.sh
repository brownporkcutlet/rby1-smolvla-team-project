#!/usr/bin/env bash
# H15 gate (prepared 2026-12-12, NOT started until the coordinator says so): a deeper pinch of the T3 ketchup bottle (ORACLE_T3_GRASP_DEPTH).
#  1) tolerance probe (no cameras, nothing recorded as a demonstration): depth 0.03 (TA) / 0.05 / 0.06, grasp point shifted by 0 and +-2 cm
#     in x and in y, seeds 0 and 3 -> is the bottle lifted in more cells than with the TA depth?
#  2) hold check: T3 demonstrations of seeds 55..79 with the chosen depth (DEPTH, default 0.05). The TA depth saved 20 of these 25
#     (hold failures at seeds 56, 60, 67, 75, 79 in the collection of 2026-12-04). Pass: at least 24 of 25 saved, no self contact.
# Holds new evaluations (NO_NEXT_EVAL) after the running one ends, releases the hold at the end, also on failure.
#   setsid nohup bash ~/vla_lab_runs/scripts/h15_gate.sh > ~/vla_lab_runs/logs/h15_gate.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h15; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DEPTH=${DEPTH:-0.05}; TAGX=${TAGX:-gate}
mkdir -p "$L"
say() { echo "$(date '+%F %T') [h15] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/h15_stopped"; exit 1; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
render_ok() { [[ $(cat "$M/render_ok_$1" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" ]]; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
grep -q ORACLE_T3_GRASP_DEPTH vla_lab/scripts/oracle.py || stop "oracle.py has no H15 switch"
render_ok T3 || stop "cameras of T3 are not verified for this boot"
(( $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) >= 18 )) || stop "disk free below 18 GiB (25 raw demonstrations are about 8 GB)"
[[ -e $EXP/T3_h15_$TAGX || -e $EXP/T3_grasp_probe/h15_$TAGX ]] && stop "an output folder of this gate exists: not touching it"
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD); depth $DEPTH; waits for the running evaluation to end"
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
while pgrep -f '^[^ ]*python[^ ]* [^ ]*(eval_smolvla\.py --task|collect_oracle\.py|grasp_probe\.py)' > /dev/null; do sleep 20; done
CELLS=""; for d in 0.03 0.05 0.06; do CELLS+="x,0,0,$d;x,0.02,0,$d;x,-0.02,0,$d;x,0,0.02,$d;x,0,-0.02,$d;"; done
for SEED in 0 3; do
  while (( $(avail_mib) < 9000 )); do sleep 30; done
  say "1) tolerance probe, seed $SEED: 15 cells (depth 0.03 / 0.05 / 0.06 x shifts 0, +-2 cm in x, +-2 cm in y)"
  choom -n 1000 -- ./run_python.sh "$S/t10_grasp_probe.py" --task T3 --seed "$SEED" --cells "$CELLS" --out "$EXP/T3_grasp_probe/h15_$TAGX/seed$SEED" < /dev/null >> "$L/probe_$TAGX.log" 2>&1
  python - "$EXP/T3_grasp_probe/h15_$TAGX/seed$SEED/summary.jsonl" >> "$L/probe_$TAGX.md" 2>&1 <<'PY'
import json, sys, collections
R = [json.loads(l) for l in open(sys.argv[1])]; by = collections.defaultdict(list)
for r in R: by[r["depth"]].append(r)
print(f"\nseed {R[0]['seed']}: " + "; ".join(f"depth {d}: " + ", ".join(f"({100*r['dx']:+.0f},{100*r['dy']:+.0f}) " + str({k: v for k, v in r.items() if 'lift' in k or 'rise' in k or 'self' in k})[:90] for r in rs) for d, rs in sorted(by.items())))
PY
done
say "1) probe ended: $(grep -c '^PROBE' "$L/probe_$TAGX.log") cells; table in logs/h15/probe_$TAGX.md"
while (( $(avail_mib) < 10000 )); do sleep 30; done
say "2) hold check: ORACLE_T3_GRASP_DEPTH=$DEPTH, seeds 55..79"
env ORACLE_T3_GRASP_DEPTH="$DEPTH" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T3 --num-demos 25 --max-attempts 25 --seed-start 55 --output "$EXP/T3_h15_$TAGX/oracle" < /dev/null >> "$L/collect_$TAGX.log" 2>&1
OUT=$(python - "$EXP/T3_h15_$TAGX" <<'PY'
import json, sys
from pathlib import Path
f = Path(sys.argv[1]); p = next(x for x in (f / "oracle_raw/oracle_attempts.jsonl", f / "oracle_raw_meta/oracle_attempts.jsonl", f / "oracle_attempts.jsonl") if x.exists())
A = [json.loads(l) for l in p.read_text().splitlines()]
bad = [(a["seed"], a.get("failure_stage")) for a in A if not a.get("saved")]; sc = [a["seed"] for a in A if a.get("self_contacts")]
print(f"saved {sum(bool(a.get('saved')) for a in A)}/{len(A)} (TA depth: 20/25); failed {bad}; self contact at seeds {sc}; " + ("PASS" if len(A) == 25 and len(bad) <= 1 and not sc else "NOT PASSED"))
PY
)
release
say "2) hold check: $OUT; evaluation hold released (collection is a separate decision)"
[[ $OUT == *" PASS" ]] && touch "$M/h15_gate_pass" || touch "$M/h15_gate_failed"
