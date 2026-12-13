#!/usr/bin/env bash
# F16 by the coordinator's decision of 2026-12-12 14:04 (plan 52-17): F10's data and settings exactly
# (demo800, VLM trained + hand-position loss 15.369, 50,000 steps, from lerobot/smolvla_base, seed 1000, batch 16, last checkpoint only)
# with ONE change: the last N layers of the vision encoder are trained too (UNFREEZE_VISION_LAST=N in train_screen.py).
# Starts the moment the F12 training is gone. N = 4, then 2, then 1: the first N whose training passes step 300 under a torch cap of
# CAP GiB (process about +0.5 GB, the size that fits next to one evaluation; F14 used the same cap) simply continues as the real
# training. An attempt that dies before step 300, or that pushes the GPU total over 16,000 MiB, is put aside and the next N is tried.
# No more than 30 minutes go into failed attempts. While this script lives, markers/chain_f16_pending makes the F15 script wait;
# it is removed when this script ends for any reason, so F15 follows without a gap.
#   setsid nohup bash ~/vla_lab_runs/scripts/f16_chain.sh > ~/vla_lab_runs/logs/f16_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz; CAP=${CAP:-10.2}; TOTAL_LIMIT=16000
say() { echo "$(date '+%F %T') [f16] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
f12busy() { pgrep -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f12' > /dev/null || pgrep -f 'full_train\.sh f12 ' > /dev/null; }
f16py() { pgrep -f '^[^ ]*python[^ ]* [^ ]*train_screen\.py .*smolvla_f16' > /dev/null; }
killf16() { pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f16'; }
peak() { python3 - "$RUNS/vram_train_f16.csv" <<'PY'
import csv, sys, collections
mx = collections.Counter(); tot = 0
try:
    for r in csv.DictReader(open(sys.argv[1])):
        tot = max(tot, int(r["total_mib"]))
        for p in r["processes"].split():
            pid, v = p.split(":"); mx[pid] = max(mx[pid], int(v))
except Exception as e:
    print(f"0 no vram record ({e})"); sys.exit()
print(f"{tot} GPU total max {tot} MiB; per process max: " + ", ".join(f"{p}:{v}" for p, v in mx.most_common(4)))
PY
}
[[ -f $TABLE && -d $DATA ]] || { say "STOPPED: $TABLE or $DATA is missing"; exit 1; }
[[ -e $RUNS/smolvla_f16 ]] && { say "STOPPED: smolvla_f16 exists"; exit 1; }
touch "$M/chain_f16_pending"
( while kill -0 $$ 2>/dev/null; do touch "$M/train_pending"; sleep 0.3; done ) & KEEP=$!
trap 'kill $KEEP ${GUARD:-} ${WATCH:-} 2>/dev/null; rm -f "$M/chain_f16_pending"' EXIT
say "chain armed (pid $$): F16 starts when the F12 training is gone (N = 4, 2, 1 under a torch cap of $CAP GiB), F15 after it; F12 is at $(grep -oE 'step:[0-9.K]+ ' "$LOGS/train_f12.log" | tail -1)"
while f12busy; do sleep 5; done
say "F12 training process is gone ($([[ -f $M/train_f12_done ]] && echo finished || echo 'NOT finished: see the [f12] lines'))"
(( $(disk_gib) >= 15 )) || { say "STOPPED: disk free $(disk_gib) GiB < 15; F16 is not started"; exit 1; }
( while kill -0 $$ 2>/dev/null; do
    if (( $(disk_gib) < 12 )); then
      say "DISK GUARD: free $(disk_gib) GiB < 12: stopping the F16 training"; echo "disk below 12 GiB" > "$M/f16_disk_stop"; killf16; break
    fi; sleep 60; done ) & GUARD=$!
T_START=$(date +%s); RESULT=none
for N in 4 2 1; do
  (( $(date +%s) - T_START > 1800 )) && { say "30 minutes went into failed attempts: F16 is given up before N=$N"; break; }
  rm -f "$M/f16_fits_$N" "$M/f16_nofit_$N"
  # early watch of this attempt: the first 300 steps decide
  ( until f16py; do sleep 2; [[ -f $M/train_f16_stopped ]] && exit 0; done
    until grep -qE 'step:300 ' "$LOGS/train_f16.log" 2>/dev/null; do f16py || break; sleep 5; done
    P=$(peak); TOT=${P%% *}; P=${P#* }
    if grep -qE 'step:300 ' "$LOGS/train_f16.log" 2>/dev/null; then
      if ! grep -q "UNFREEZE VISION LAST $N installed" "$LOGS/train_f16.log" || ! grep -q 'FK LOSS WEIGHT 15.369 installed' "$LOGS/train_f16.log"; then
        say "N=$N: a switch line is missing in train_f16.log at step 300: stopping this attempt"; echo "switch line missing" > "$M/f16_nofit_$N"; killf16
      elif (( TOT > TOTAL_LIMIT )); then
        say "N=$N passed step 300 but the GPU total reached $TOT MiB > $TOTAL_LIMIT: stopping this attempt | $P"; echo "total $TOT" > "$M/f16_nofit_$N"; killf16
      else
        say "N=$N passed step 300 under the torch cap of $CAP GiB and continues as the F16 training: $P | $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$LOGS/train_f16.log" | tail -1) | $(grep -E '^UNFREEZE VISION' "$LOGS/train_f16.log" | tail -1 | cut -c1-140) | $(grep -oE 'step:300 .*' "$LOGS/train_f16.log" | tail -1 | cut -c1-110)"
        echo "$P" > "$M/f16_fits_$N"
      fi
    else
      say "N=$N died before step 300 under the torch cap of $CAP GiB: $P | $(grep -E 'OutOfMemory|out of memory|Error' "$LOGS/train_f16.log" | tail -1 | cut -c1-260)"
      echo "died before step 300" > "$M/f16_nofit_$N"
    fi ) & WATCH=$!
  say "starting attempt N=$N: UNFREEZE_VISION_LAST=$N on top of F10's command"
  STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f10_r[23] ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE UNFREEZE_VISION_LAST=$N CHAIN_HOLD=1 \
    bash "$S/full_train.sh" f16 "$DATA" "$CAP" "T3 T10" --policy.train_expert_only=false > "$LOGS/f16_train.out" 2>&1 < /dev/null
  wait $WATCH 2>/dev/null
  if [[ -f $M/train_f16_done ]]; then RESULT=$N; break; fi
  TS=$(date +%m%d_%H%M%S)
  if [[ -f $M/f16_fits_$N ]]; then
    say "F16 (N=$N) passed step 300 but did NOT finish: $(grep STOPPED "$LOGS/f16_train.out" | tail -1 | cut -c1-240). No further attempt."
    break
  fi
  # put the failed attempt aside (nothing is deleted) and try the next N
  [[ -e $RUNS/smolvla_f16 ]] && mv "$RUNS/smolvla_f16" "$RUNS/smolvla_f16_tryN${N}_$TS"
  for f in "$LOGS/train_f16.log" "$RUNS/vram_train_f16.csv" "$LOGS/f16_train.out" "$M/train_f16_stopped"; do [[ -e $f ]] && mv "$f" "${f}.tryN${N}_$TS"; done
  sleep 10
done
if [[ $RESULT != none ]]; then
  echo "$RESULT" > "$M/f16_layers"
  say "F16 training finished with N=$RESULT; T3 and T10 are queued (rule: T3 + T10 >= 67 -> the other eight). $(peak | cut -d' ' -f2-)"
  LOWER='^eval_f10_r[23] ' setsid nohup bash "$S/stage_finish.sh" f16 "T3 T10" eval_f10_r1 67 "T2 T9 T1 T7 T4 T5 T6 T8" > "$LOGS/f16_stage_finish.out" 2>&1 < /dev/null &
else
  say "F16 has no finished training (see the lines above); F15 follows now"
fi
