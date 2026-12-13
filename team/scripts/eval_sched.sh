#!/usr/bin/env bash
# Evaluate one checkpoint on T1..T10 x 50 with up to two slots that take tasks from one queue, so
# every task is evaluated exactly once. The evaluation itself is the unmodified ./vla_lab/eval_smolvla.sh;
# extra arguments (e.g. --n-action-steps 10) are passed to it unchanged.
#   bash eval_sched.sh <OUT_DIR> <TAG> [extra eval args...]
# While the H2 data/training pipeline is active (markers/h2_state == active): one slot only, and only the
# memory-light tasks (LIGHT_ORDER); the heavy scenes wait until training is over. Afterwards two slots.
# A slot does not start a task while MemAvailable < 4 GiB. Training is never touched from here.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
OUT=$(realpath -m "$1"); TAG=$2; shift 2; EXTRA=("$@")
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
POLICY=${POLICY:-$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model}
ORDER=${ORDER:-"T9 T10 T5 T7 T3 T2 T8 T1 T4 T6"}      # slowest first (baseline r1 wall times)
LIGHT_ORDER=${LIGHT_ORDER:-"T6 T4 T1 T8 T2 T3"}
MAX_SLOTS=${MAX_SLOTS:-2}
MIN_RAM_START_GIB=4
Q=$LOGS/${TAG}_queue.txt; LOCK=$LOGS/${TAG}_queue.lock
mkdir -p "$OUT" "$M"; cd ~/lightwheel_rby1_transfer
say() { echo "$(date '+%F %T') [$TAG] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
done_task() { [[ -f $OUT/$1/summary.json ]]; }
h2_active() { [[ $(cat "$M/h2_state" 2>/dev/null) == active ]]; }
others_running() { pgrep -f 'eval_smolvla.py --task|train_smolvla.py|collect_oracle.py|export_dataset.py' > /dev/null; }
pick() {
  ( flock 9
    [[ -s $Q ]] || exit 0
    if h2_active; then
      for T in $LIGHT_ORDER; do
        if grep -qx "$T" "$Q"; then sed -i "/^$T\$/d" "$Q"; echo "$T"; exit 0; fi
      done
      exit 0      # only heavy scenes are left: wait for the training to end
    fi
    T=$(head -1 "$Q"); sed -i 1d "$Q"; echo "$T"
  ) 9> "$LOCK"
}

[[ -d $POLICY ]] || { say "STOPPED: no policy at $POLICY"; echo "no policy" > "$M/${TAG}_stopped"; exit 1; }
: > "$Q"
for T in $ORDER; do
  done_task "$T" && continue
  if [[ -d $OUT/$T ]]; then   # unfinished leftovers of an earlier run are kept aside, never mixed in
    mkdir -p "${OUT}_partial"; mv "$OUT/$T" "${OUT}_partial/${T}_$(date +%m%d_%H%M%S)"; say "moved unfinished $T to ${OUT}_partial"
  fi
  echo "$T" >> "$Q"
done
say "start (pid $$): policy $POLICY | output $OUT | extra args [${EXTRA[*]:-}] | queue [$(tr '\n' ' ' < "$Q")] | H2 active: $(h2_active && echo yes || echo no)"
python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_${TAG}.csv" < /dev/null > /dev/null 2>&1 &
VMON=$!

slot() {
  local w=$1 T t0
  while [[ -s $Q ]]; do
    [[ -f $M/${TAG}_abort ]] && return
    if (( w > 1 )) && h2_active; then sleep 60; continue; fi
    if (( $(avail_gib) < MIN_RAM_START_GIB )) && others_running; then sleep 60; continue; fi
    T=$(pick)
    if [[ -z $T ]]; then sleep 60; continue; fi
    t0=$(date +%s)
    say "slot $w: $T start (MemAvailable $(avail_gib) GiB, H2 active: $(h2_active && echo yes || echo no))"
    setsid ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$OUT" --tasks "$T" "${EXTRA[@]}" < /dev/null >> "$LOGS/${TAG}_slot$w.log" 2>&1 &
    wait $!
    if done_task "$T"; then
      say "slot $w: $T done in $(( ($(date +%s)-t0)/60 )) min: $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['successes'],'/',d['episodes'])" "$OUT/$T/summary.json")"
    else
      say "slot $w: $T ended WITHOUT summary.json (see ${TAG}_slot$w.log); evaluation stops"; touch "$M/${TAG}_abort"; return
    fi
  done
}

SP=()
for w in $(seq 1 "$MAX_SLOTS"); do slot "$w" & SP+=($!); sleep 120; done
wait "${SP[@]}"
kill "$VMON" 2>/dev/null
left=""; for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do done_task "$T" || left="$left $T"; done
if [[ -n $left ]]; then say "STOPPED: tasks without summary.json:$left"; echo "missing$left" > "$M/${TAG}_stopped"; exit 1; fi
bad=$(python - "$OUT" <<'PY'
import json, sys, glob, os
out = []
for i in range(1, 11):
    d = os.path.join(sys.argv[1], f"T{i}")
    ep = json.load(open(os.path.join(d, "episodes.json"))); z = len(glob.glob(os.path.join(d, "episode_seed*.npz")))
    if len(ep) != 50 or z != 50 or len({e["seed"] for e in ep}) != 50:
        out.append(f"T{i}:{len(ep)}/{z}")
print(" ".join(out))
PY
)
[[ -z $bad ]] && say "check: every task has exactly 50 distinct episodes" || say "WARNING: episode counts are not 50: $bad"
./run_python.sh vla_lab/scripts/eval_summary.py --output "$OUT" < /dev/null > "$LOGS/${TAG}_results.txt" 2>&1
python vla_lab/scripts/failure_analysis.py --eval "$OUT" --md "$LOGS/${TAG}_failure_analysis.md" < /dev/null > "$LOGS/${TAG}_failure_analysis.txt" 2>&1
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_${TAG}.csv" > "$LOGS/${TAG}_vram_summary.txt" 2>&1
nice -n 10 python "$RUNS/scripts/diagnose_eval.py" --eval "$OUT" ${N_ACTION_STEPS:+--n-action-steps "$N_ACTION_STEPS"} < /dev/null > "$LOGS/${TAG}_diagnose.out" 2>&1
cp -p "$LOGS/${TAG}_results.txt" "$LOGS/${TAG}_failure_analysis.txt" "$LOGS/${TAG}_vram_summary.txt" "$OUT/" 2>/dev/null
touch "$M/${TAG}_done"
say "done: $(grep -E '^macro' "$LOGS/${TAG}_results.txt" | tail -1) | VRAM $(cut -c1-140 "$LOGS/${TAG}_vram_summary.txt")"
