#!/usr/bin/env bash
# Grasp tolerance maps for the T10 cans and the T3 bottle with deeper grasps (TCP 3, 4.5, 6 cm below the top), hand shifted by
# 2.25 and 3 cm in x and y (seed 0, no cameras, nothing recorded as a demonstration). Lowest-but-one priority: starts after the
# T5 tests, only when the next evaluation in the list is a third-round job, and holds the lane while it runs (released here).
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/e2_maps; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
mkdir -p "$L"
say() { echo "$(date '+%F %T') [e2-maps] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
low_priority_next() { local h; h=$(head -1 "$LOGS/eval_jobs.txt" 2>/dev/null); [[ -z $h || $h == eval_baseline_r3* || $h == eval_combo_r3* ]]; }
cd ~/lightwheel_rby1_transfer
until [[ -f $M/e1_t5_done ]]; do sleep 60; done
say "waits for a free lane (pid $$)"
while :; do
  if low_priority_next && [[ ! -f $RUNS/NO_NEXT_EVAL ]]; then
    touch "$RUNS/NO_NEXT_EVAL"; HELD=1
    while pgrep -f 'eval_smolvl[a].py --task|collect_oracl[e].py' > /dev/null; do
      low_priority_next || break
      sleep 20
    done
    low_priority_next && ! pgrep -f 'eval_smolvl[a].py --task|collect_oracl[e].py' > /dev/null && break
    release
  fi
  sleep 60
done
say "start: lane held for the grasp tolerance maps"
OFFS="0,0 0.0225,0 -0.0225,0 0,0.0225 0,-0.0225 0.03,0 -0.03,0 0,0.03 0,-0.03"
for task in T10 T3; do
  out=$EXP/${task}_grasp_probe/map_depth
  if [[ ! -f $M/e2_${task}_done ]]; then
    CELLS=""; for d in 0.03 0.045 0.06; do for c in $OFFS; do CELLS+="x,$c,$d;"; done; done
    while (( $(avail_mib) < 9000 )); do sleep 20; done
    choom -n 1000 -- ./run_python.sh "$S/grasp_probe2.py" --task "$task" --cells "$CELLS" --out "$out" < /dev/null >> "$L/$task.log" 2>&1
    touch "$M/e2_${task}_done"
  fi
  python - "$out/summary.jsonl" "$task" <<'PY' > "$L/${task}_table.md" 2>&1
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]; task = sys.argv[2]
objs = ["alphabet_soup", "tomato_sauce"] if task == "T10" else ["ketchup"]
print(f"| depth below the top | shift x / y (cm) | " + " | ".join(f"{o}: lifted (rise cm, pushed before the close cm, opening held)" for o in objs) + " | self contact |\n|---|---|" + "---|" * (len(objs) + 1))
cnt = collections.Counter(); tot = collections.Counter()
for r in rows:
    cells = []
    for o in objs:
        x = r.get(o, {}); cells.append(f"{'YES' if x.get('lifted') else 'no'} ({x.get('rise_cm')}, {x.get('pushed_before_close_cm')}, {x.get('opening_hold')})")
        off = (r["dx"], r["dy"]) != (0, 0)
        if off: tot[(r["depth"], o)] += 1; cnt[(r["depth"], o)] += bool(x.get("lifted"))
    print(f"| {100*r['depth']:.1f} cm | {100*r['dx']:+.2f} / {100*r['dy']:+.2f} | " + " | ".join(cells) + f" | {r['self_contacts'] or '-'} |")
for (d, o), n in sorted(tot.items()):
    print(f"depth {100*d:.1f} cm, {o}: lifted in {cnt[(d, o)]} of {n} shifted cells")
PY
  say "$task map: $(grep '^depth' "$L/${task}_table.md" | tr '\n' ';' | cut -c1-600)"
done
touch "$M/e2_maps_done"
