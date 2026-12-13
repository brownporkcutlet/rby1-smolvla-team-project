#!/usr/bin/env bash
# Evaluate one checkpoint on T1..T10 x 50 with two worker slots that take tasks from one queue
# (slowest task first), so each task is evaluated exactly once and the slots stay balanced.
# The evaluation itself is the unmodified ./vla_lab/eval_smolvla.sh; extra arguments are passed to it.
#   setsid nohup bash eval_queue.sh <OUT_DIR> <TAG> [--n-action-steps 10 ...] > ~/vla_lab_runs/logs/<TAG>_queue.out 2>&1 < /dev/null &
# Environment: POLICY (default: baseline last checkpoint), ORDER (task order), WORKERS (default 2).
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
OUT=$(realpath -m "$1"); TAG=$2; shift 2; EXTRA=("$@")
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
POLICY=${POLICY:-$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model}
ORDER=${ORDER:-"T9 T5 T10 T7 T3 T8 T2 T1 T4 T6"}
WORKERS=${WORKERS:-2}
MIN_RAM_START_GIB=6     # a slot waits for this much MemAvailable before it starts a task
MIN_RAM_RUN_GIB=3       # below this the second slot's task is ended and put back in the queue
MIN_FREE_RUN_MIB=2048
Q=$LOGS/${TAG}_queue.txt; LOCK=$LOGS/${TAG}_queue.lock
mkdir -p "$OUT" "$M"; cd ~/lightwheel_rby1_transfer
say() { echo "$(date '+%F %T') [$TAG] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
free_mib() { df -BM --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
done_task() { [[ -f $OUT/$1/summary.json ]]; }
pop() { ( flock 9; T=$(head -1 "$Q" 2>/dev/null); [[ -n $T ]] && sed -i 1d "$Q"; echo "$T" ) 9> "$LOCK"; }
push_front() { ( flock 9; { echo "$1"; cat "$Q"; } > "$Q.tmp" && mv "$Q.tmp" "$Q" ) 9> "$LOCK"; }

[[ -d $POLICY ]] || { say "STOPPED: no policy at $POLICY"; exit 1; }
: > "$Q"
for T in $ORDER; do
  if done_task "$T"; then continue; fi
  if [[ -d $OUT/$T ]]; then   # unfinished leftovers of an earlier run are kept aside, never mixed in
    mkdir -p "${OUT}_partial"; mv "$OUT/$T" "${OUT}_partial/${T}_$(date +%m%d_%H%M%S)"; say "moved unfinished $T to ${OUT}_partial"
  fi
  echo "$T" >> "$Q"
done
say "start (pid $$): policy $POLICY, output $OUT, extra args [${EXTRA[*]}], queue [$(tr '\n' ' ' < "$Q")]"
python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_${TAG}.csv" < /dev/null > /dev/null 2>&1 &
VMON=$!

worker() {
  local w=$1 T t0
  while :; do
    [[ -f $M/${TAG}_abort ]] && return
    T=$(pop); [[ -z $T ]] && return
    while (( $(avail_gib) < MIN_RAM_START_GIB )) && pgrep -f "eval_smolvla.py --task" > /dev/null; do sleep 30; done
    echo "$T" > "$LOGS/${TAG}_slot$w.task"
    t0=$(date +%s)
    setsid ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$OUT" --tasks "$T" "${EXTRA[@]}" < /dev/null >> "$LOGS/${TAG}_slot$w.log" 2>&1 &
    echo $! > "$LOGS/${TAG}_slot$w.pid"
    wait $!
    : > "$LOGS/${TAG}_slot$w.task"
    if done_task "$T"; then
      say "slot $w: $T done in $(( ($(date +%s)-t0)/60 )) min: $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['successes'],'/',d['episodes'])" "$OUT/$T/summary.json")"
    elif [[ -f $LOGS/${TAG}_slot$w.requeued ]]; then
      rm -f "$LOGS/${TAG}_slot$w.requeued"; say "slot $w: $T was put back in the queue (low memory); this slot ends"; return
    else
      say "slot $w: $T ended WITHOUT summary.json (see ${TAG}_slot$w.log)"; touch "$M/${TAG}_abort"; return
    fi
  done
}

for w in $(seq 1 "$WORKERS"); do worker "$w" & WP[$w]=$!; sleep 150; done
# watch memory and disk while the slots work
while :; do
  alive=0; for w in $(seq 1 "$WORKERS"); do kill -0 "${WP[$w]}" 2>/dev/null && alive=1; done
  (( alive )) || break
  if (( $(avail_gib) < MIN_RAM_RUN_GIB )) && kill -0 "${WP[2]:-0}" 2>/dev/null && [[ -s $LOGS/${TAG}_slot2.task ]]; then
    T=$(cat "$LOGS/${TAG}_slot2.task"); p=$(cat "$LOGS/${TAG}_slot2.pid")
    say "MemAvailable $(avail_gib) GiB < $MIN_RAM_RUN_GIB GiB: ending slot 2's $T and putting it back in the queue"
    touch "$LOGS/${TAG}_slot2.requeued"
    kill -TERM -- -"$p" 2>/dev/null; sleep 20; kill -KILL -- -"$p" 2>/dev/null; sleep 5
    if [[ -d $OUT/$T ]] && ! done_task "$T"; then mkdir -p "${OUT}_partial"; mv "$OUT/$T" "${OUT}_partial/${T}_$(date +%m%d_%H%M%S)"; fi
    push_front "$T"
  fi
  if (( $(free_mib) < MIN_FREE_RUN_MIB )); then
    say "disk free $(free_mib) MiB < $MIN_FREE_RUN_MIB MiB: ending all slots"; touch "$M/${TAG}_abort"
    for w in $(seq 1 "$WORKERS"); do p=$(cat "$LOGS/${TAG}_slot$w.pid" 2>/dev/null); [[ -n $p ]] && kill -TERM -- -"$p" 2>/dev/null; done
  fi
  sleep 30
done
kill "$VMON" 2>/dev/null
left=""; for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do done_task "$T" || left="$left $T"; done
if [[ -n $left ]]; then say "STOPPED: tasks without summary.json:$left"; echo "missing$left" > "$M/${TAG}_stopped"; exit 1; fi
# every task exactly once, 50 episodes each
bad=$(python - "$OUT" <<'PY'
import json, sys, glob, os
out = []
for i in range(1, 11):
    d = os.path.join(sys.argv[1], f"T{i}")
    n = len(json.load(open(os.path.join(d, "episodes.json")))); z = len(glob.glob(os.path.join(d, "episode_seed*.npz")))
    if n != 50 or z != 50:
        out.append(f"T{i}:{n}/{z}")
print(" ".join(out))
PY
)
[[ -z $bad ]] || say "WARNING: episode counts are not 50: $bad"
./run_python.sh vla_lab/scripts/eval_summary.py --output "$OUT" < /dev/null > "$LOGS/${TAG}_results.txt" 2>&1
python vla_lab/scripts/failure_analysis.py --eval "$OUT" --md "$LOGS/${TAG}_failure_analysis.md" < /dev/null > "$LOGS/${TAG}_failure_analysis.txt" 2>&1
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_${TAG}.csv" > "$LOGS/${TAG}_vram_summary.txt" 2>&1
nice -n 10 python "$RUNS/scripts/diagnose_eval.py" --eval "$OUT" ${N_ACTION_STEPS:+--n-action-steps "$N_ACTION_STEPS"} < /dev/null > "$LOGS/${TAG}_diagnose.out" 2>&1
touch "$M/${TAG}_done"
say "done: $(grep -E '^macro' "$LOGS/${TAG}_results.txt" | tail -1) | VRAM $(cut -c1-120 "$LOGS/${TAG}_vram_summary.txt")"
