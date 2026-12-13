#!/usr/bin/env bash
# Baseline evaluation r1: finish sooner without evaluating anything twice.
#   lane A (T10 T7 T6 T1) ends first. Its slot then takes T5, the slowest task lane B has left.
#   Lane B's shell (T9 T3 T5 T2 T4 T8) is frozen while its T3 simulator runs, so it can never start T5;
#   when T3 is written, that shell is ended and the freed slot runs T2 T4 T8.
# Same ./vla_lab/eval_smolvla.sh command, same policy, same output folder, default n_action_steps, videos kept.
#   setsid nohup bash ~/vla_lab_runs/scripts/rebalance_eval_r1.sh > ~/vla_lab_runs/logs/rebalance_eval_r1.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers
EVAL=$RUNS/eval_baseline_r1
POLICY=$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model
LANE_B_BASH=${LANE_B_BASH:-418621}     # eval_smolvla.sh of lane B
AFTER_PID=${AFTER_PID:-17873}          # baseline_after_collect.sh (only watches the two original lanes)
cd ~/lightwheel_rby1_transfer
say() { echo "$(date '+%F %T') [rebalance] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
done_task() { [[ -f $EVAL/$1/summary.json ]]; }
running() { pgrep -f "eval_smolvla.py --task $1 " > /dev/null; }
finals() {
  local left="" T
  for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do done_task "$T" || left="$left $T"; done
  if [[ -n $left ]]; then say "STOPPED: tasks without summary.json:$left (see eval_baseline_r1_*.log)"; echo "rebalance: missing$left" > "$M/rebalance_stopped"; exit 1; fi
  bad=$(python - "$EVAL" <<'PY'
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
  [[ -z $bad ]] && say "check: every task has exactly 50 episodes" || say "WARNING: episode counts are not 50: $bad"
  ./run_python.sh vla_lab/scripts/eval_summary.py --output "$EVAL" < /dev/null > "$LOGS/eval_baseline_r1_results.txt" 2>&1
  python vla_lab/scripts/failure_analysis.py --eval "$EVAL" --md "$LOGS/failure_analysis_baseline_r1.md" < /dev/null > "$LOGS/failure_analysis_baseline_r1.txt" 2>&1
  for f in "$RUNS"/vram_eval_baseline*.csv; do echo "$f $(python vla_lab/scripts/vram_monitor.py --summary "$f" 2>&1)"; done > "$LOGS/vram_eval_baseline_summary.txt"
  nice -n 10 python "$RUNS/scripts/diagnose_eval.py" --eval "$EVAL" < /dev/null > "$LOGS/eval_baseline_r1_diagnose.out" 2>&1
  touch "$M/stage_eval_done"
  say "E evaluation done: $(grep -E '^macro' "$LOGS/eval_baseline_r1_results.txt" | tail -1)"
}
next_eval() {   # keep the PC busy: same checkpoint, re-plan every 10 steps, new output folder
  [[ -f $RUNS/NO_NEXT_EVAL || -d $RUNS/eval_n10_r1 ]] && { say "next evaluation not started (NO_NEXT_EVAL or eval_n10_r1 exists)"; return; }
  order=$(python - "$EVAL" <<'PY'
import json, sys, os
w = {f"T{i}": json.load(open(os.path.join(sys.argv[1], f"T{i}", "summary.json")))["wall_minutes"] for i in range(1, 11)}
print(" ".join(sorted(w, key=w.get, reverse=True)))
PY
)
  say "starting eval_n10_r1 (--n-action-steps 10), task order by r1 wall time: $order"
  ORDER="$order" N_ACTION_STEPS=10 setsid nohup bash "$RUNS/scripts/eval_queue.sh" "$RUNS/eval_n10_r1" eval_n10_r1 --n-action-steps 10 \
      > "$LOGS/eval_n10_r1_queue.out" 2>&1 < /dev/null &
}

say "start (pid $$): waiting for lane A (T10 T7 T6 T1)"
until done_task T10 && done_task T7 && done_task T6 && done_task T1; do
  [[ -f $M/stage_eval_done ]] && { say "evaluation already finished"; exit 0; }
  sleep 20
done
while running T1; do sleep 5; done   # let lane A's simulator close
[[ -f $M/stage_eval_done ]] && { say "evaluation already finished"; exit 0; }

if done_task T5 || running T5 || [[ -d $EVAL/T5 ]]; then
  say "T5 was already started by lane B: leaving lane B alone, only waiting for it"
  while kill -0 "$LANE_B_BASH" 2>/dev/null; do sleep 30; done
  sleep 20; [[ -f $M/stage_eval_done ]] || finals
  next_eval; exit 0
fi

# from here on this script owns the end of the evaluation; the original watcher would report a false stop
if ps -o cmd= -p "$AFTER_PID" 2>/dev/null | grep -q baseline_after_collect; then
  kill "$AFTER_PID" 2>/dev/null && say "ended baseline_after_collect.sh (pid $AFTER_PID); this script finishes stage E"
fi
ps -o cmd= -p "$LANE_B_BASH" 2>/dev/null | grep -q 'eval_smolvla.sh' || say "note: pid $LANE_B_BASH is not lane B's eval_smolvla.sh (already gone?)"

say "lane C start: T5 (lane A's slot)"
setsid python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_eval_baseline_C.csv" -- \
    ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$EVAL" --tasks "T5" < /dev/null > "$LOGS/eval_baseline_r1_C.log" 2>&1 &
CPID=$!

# freeze lane B's shell as soon as its T3 simulator is running (or T3 is already written): it cannot start T5
until running T3 || done_task T3; do
  kill -0 "$LANE_B_BASH" 2>/dev/null || break
  sleep 1
done
if kill -0 "$LANE_B_BASH" 2>/dev/null; then
  kill -STOP "$LANE_B_BASH" && say "lane B shell frozen during T3 (its T3 simulator keeps running)"
fi
until done_task T3 && ! running T3; do
  running T3 || done_task T3 || { say "lane B's T3 ended without summary.json"; break; }
  sleep 5
done
if kill -0 "$LANE_B_BASH" 2>/dev/null; then
  kill -KILL "$LANE_B_BASH" 2>/dev/null; say "lane B shell ended after T3"
fi
sleep 3
# safety net: lane B must not have a T5 process (lane C owns T5)
for p in $(pgrep -f "eval_smolvla.py --task T5 "); do
  [[ $(ps -o ppid= -p "$p" | tr -d ' ') == "$LANE_B_BASH" ]] && { kill -TERM "$p" 2>/dev/null; say "ended a duplicate T5 process $p of lane B"; }
done

D_TASKS=""
for T in T2 T4 T8; do
  done_task "$T" && continue
  if [[ -d $EVAL/$T ]]; then   # unfinished leftovers are kept aside, never mixed in
    mkdir -p "${EVAL}_partial"; mv "$EVAL/$T" "${EVAL}_partial/${T}_$(date +%m%d_%H%M%S)"; say "moved unfinished $T to ${EVAL}_partial"
  fi
  D_TASKS="$D_TASKS $T"
done
DPID=""
if done_task T3 && [[ -n $D_TASKS ]]; then
  say "lane D start:$D_TASKS (lane B's slot)"
  setsid ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$EVAL" --tasks "${D_TASKS# }" < /dev/null > "$LOGS/eval_baseline_r1_D.log" 2>&1 &
  DPID=$!
fi
for p in $CPID $DPID; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
finals
next_eval
