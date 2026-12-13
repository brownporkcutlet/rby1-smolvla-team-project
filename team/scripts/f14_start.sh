#!/usr/bin/env bash
# F14 by the coordinator's decision of 2026-12-12 04:41 (plan 52-14 B): the same 800 demonstrations and settings as F10
# (demo800, F3 setting = VLM trained + hand-position loss 15.369, 50,000 steps, warm-up 1,000, peak 1e-4, cosine to 50,000, floor 2.5e-6)
# with ONE change: --policy.freeze_vision_encoder=false (every model so far kept the vision encoder frozen).
# From lerobot/smolvla_base, seed 1000, batch 16, last checkpoint only.
# The GPU has no room to measure this next to F12 (8.4 GB) and an evaluation (5.1 GB), so F12 is stopped first
# ("stopped because the owner's goal changed to T3 / T10"; it had no checkpoint yet). F14 then starts under a torch cap of
# CAP GiB (process about +0.4 GB), which is what fits next to one evaluation. If it dies before step 300 (out of memory under the cap),
# F12 is started again from scratch and the numbers are logged; otherwise F14 simply continues as the real training.
#   setsid nohup bash ~/vla_lab_runs/scripts/f14_start.sh > ~/vla_lab_runs/logs/f14_start.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz; CAP=${CAP:-10.2}
say() { echo "$(date '+%F %T') [f14] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
f12py() { pgrep -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f12' > /dev/null; }
f14py() { pgrep -f '^[^ ]*python[^ ]* [^ ]*train_screen\.py .*smolvla_f14' > /dev/null; }
[[ -f $TABLE && -d $DATA ]] || { say "STOPPED: $TABLE or $DATA is missing"; exit 1; }
[[ -e $RUNS/smolvla_f14 ]] && { say "STOPPED: smolvla_f14 exists"; exit 1; }
(( $(disk_gib) >= 15 )) || { say "STOPPED: disk free $(disk_gib) GiB < 15"; exit 1; }

# one evaluation lane during the hand-over: keep markers/train_pending alive until F14's own trainer holds it
( while kill -0 $$ 2>/dev/null; do touch "$M/train_pending"; sleep 1; done ) & KEEP=$!
trap 'kill $KEEP ${GUARD:-} ${WATCH:-} 2>/dev/null' EXIT

if f12py; then
  LAST=$(grep -oE 'step:[0-9.K]+ ' "$LOGS/train_f12.log" | tail -1)
  say "stopping the F12 training at ${LAST:-step ?} (plan 52-14 B: stopped because the owner's goal changed to T3 / T10; no checkpoint existed, nothing to keep)"
  echo "stopped at ${LAST:-?} on $(date '+%F %T') for F14 (plan 52-14 B, owner's goal changed to T3/T10)" > "$M/f12_stopped_for_f14"
  pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f12'
  for k in $(seq 60); do f12py || pgrep -f 'full_train.sh f12 ' > /dev/null || break; sleep 2; done
  f12py && { say "STOPPED: the F12 training did not exit"; exit 1; }
  sleep 5
fi
( while kill -0 $$ 2>/dev/null; do
    if (( $(disk_gib) < 12 )); then
      say "DISK GUARD: free $(disk_gib) GiB < 12: stopping the F14 training"; echo "disk below 12 GiB" > "$M/f14_disk_stop"
      pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f14'; break
    fi; sleep 60; done ) & GUARD=$!

# early watch: the first 300 steps decide whether F14 fits under the cap next to one evaluation
( until f14py; do sleep 2; [[ -f $M/train_f14_stopped ]] && exit 0; done
  until grep -qE 'step:300 ' "$LOGS/train_f14.log" 2>/dev/null; do f14py || break; sleep 5; done
  PEAK=$(python3 - "$RUNS/vram_train_f14.csv" <<'PY'
import csv, sys, collections
mx = collections.Counter(); tot = 0
for r in csv.DictReader(open(sys.argv[1])):
    tot = max(tot, int(r["total_mib"]))
    for p in r["processes"].split():
        pid, v = p.split(":"); mx[pid] = max(mx[pid], int(v))
print(f"GPU total max {tot} MiB; per process max: " + ", ".join(f"{p}:{v}" for p, v in mx.most_common(4)))
PY
)
  if grep -qE 'step:300 ' "$LOGS/train_f14.log" 2>/dev/null; then
    say "F14 passed step 300 under the torch cap of $CAP GiB: $PEAK | $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$LOGS/train_f14.log" | tail -1) | $(grep -oE 'step:300 .*' "$LOGS/train_f14.log" | tail -1 | cut -c1-110)"
    touch "$M/f14_fits"
  else
    say "F14 died before step 300 under the torch cap of $CAP GiB: $PEAK | $(grep -E 'OutOfMemory|out of memory|Error' "$LOGS/train_f14.log" | tail -1 | cut -c1-300)"
    touch "$M/f14_does_not_fit"
  fi ) & WATCH=$!

STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f10_r[23] ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE CHAIN_HOLD=1 \
  bash "$S/full_train.sh" f14 "$DATA" "$CAP" "T3 T10" --policy.train_expert_only=false --policy.freeze_vision_encoder=false > "$LOGS/f14_train.out" 2>&1 < /dev/null
wait $WATCH 2>/dev/null
if [[ -f $M/train_f14_done ]]; then
  say "F14 training finished; T3 and T10 are queued (rule: T3 + T10 >= 67 -> the other eight)"
  kill $KEEP $GUARD 2>/dev/null; sleep 2; mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)" 2>/dev/null; echo 2 > "$RUNS/MAX_EVAL_LANES"
  LOWER='^eval_f10_r[23] ' exec bash "$S/stage_finish.sh" f14 "T3 T10" eval_f10_r1 67 "T2 T9 T1 T7 T4 T5 T6 T8"
fi
say "F14 training did NOT finish: $(grep STOPPED "$LOGS/f14_train.out" | tail -1 | cut -c1-240)"
if [[ -f $M/f14_does_not_fit && ! -e $RUNS/smolvla_f12 ]]; then
  say "F14 does not fit next to an evaluation: starting F12 (100,000 steps) again from scratch, as plan 52-14 B says for this case"
  [[ -f $M/train_f12_stopped ]] && mv "$M/train_f12_stopped" "$M/train_f12_stopped_$(date +%m%d_%H%M)"
  setsid nohup bash "$S/f12_start.sh" > "$LOGS/f12_start.out" 2>&1 < /dev/null &
  sleep 20; setsid nohup bash "$S/f12_stage.sh" > "$LOGS/f12_stage.out" 2>&1 < /dev/null &
  sleep 30    # F12's own trainer touches train_pending before this script's keeper stops
fi
