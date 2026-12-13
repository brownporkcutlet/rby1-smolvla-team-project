#!/usr/bin/env bash
# F15 by the coordinator's decision of 2026-12-12 08:38 (plan 52-16): F10's data and settings exactly
# (demo800, VLM trained + hand-position loss 15.369, 50,000 steps, from lerobot/smolvla_base, seed 1000, batch 16, last checkpoint only)
# with ONE change: the policy does not see the two finger-opening columns of observation.state (HIDE_STATE_DIMS=14,15 in train_screen.py:
# their std in the saved normaliser is infinity, so training and the unchanged evaluation code both feed 0).
# Plan 52-17 (2026-12-12 14:04): F16 goes first. This script waits until the F12 training is gone AND f16_chain.sh has ended
# (markers/chain_f16_pending removed, no F16 training process), then starts at once; it keeps the one-simulator hold across the hand-over.
# Stage 1 is T3 then T10.
# Refuses to start unless both pre-flight markers exist: f15_cpu_check_ok (f15_cpu_check.py) and f15_evalpath_ok (f15_evalpath_check.sh).
#   setsid nohup bash ~/vla_lab_runs/scripts/f15_start.sh > ~/vla_lab_runs/logs/f15_start.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz; CAP=9.5
say() { echo "$(date '+%F %T') [f15] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
f12busy() { pgrep -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f12' > /dev/null || pgrep -f 'full_train\.sh f12 ' > /dev/null; }
f15py() { pgrep -f '^[^ ]*python[^ ]* [^ ]*train_screen\.py .*smolvla_f15' > /dev/null; }
[[ -f $TABLE && -d $DATA ]] || { say "STOPPED: $TABLE or $DATA is missing"; exit 1; }
[[ -e $RUNS/smolvla_f15 ]] && { say "STOPPED: smolvla_f15 exists"; exit 1; }
say "chain armed (pid $$): F15 starts when the F12 training and the F16 chain are gone; F12 is at $(grep -oE 'step:[0-9.K]+ ' "$LOGS/train_f12.log" | tail -1)"
# one evaluation lane during the hand-over: keep markers/train_pending alive from now (F12 holds it anyway) until this script ends,
# so that no second simulator slips in between F12's end and F15's start
( while kill -0 $$ 2>/dev/null; do touch "$M/train_pending"; sleep 0.3; done ) & KEEP=$!
trap 'kill $KEEP ${GUARD:-} ${WATCH:-} 2>/dev/null' EXIT
f16busy() { [[ -f $M/chain_f16_pending ]] || pgrep -f '^bash [^ ]*f16_chain\.sh' > /dev/null || pgrep -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f16' > /dev/null || pgrep -f '^bash [^ ]*full_train\.sh f16 ' > /dev/null; }
while f12busy || f16busy; do sleep 5; done
finish_hold() { kill $KEEP ${GUARD:-} 2>/dev/null; sleep 1; [[ -f $M/train_pending ]] && mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)"; echo 2 > "$RUNS/MAX_EVAL_LANES"; }
say "F12 and the F16 chain are gone (F12 $([[ -f $M/train_f12_done ]] && echo finished || echo 'NOT finished'), F16 $([[ -f $M/train_f16_done ]] && echo "finished, N=$(cat "$M/f16_layers" 2>/dev/null)" || echo 'has no finished training'))"
for mk in f15_cpu_check_ok f15_evalpath_ok; do
  [[ -f $M/$mk ]] || { say "STOPPED: pre-flight marker $mk is missing; F15 is not started"; echo "missing $mk" > "$M/train_f15_stopped"; finish_hold; exit 1; }
done
(( $(disk_gib) >= 15 )) || { say "STOPPED: disk free $(disk_gib) GiB < 15"; echo "disk" > "$M/train_f15_stopped"; finish_hold; exit 1; }
( while kill -0 $$ 2>/dev/null; do
    if (( $(disk_gib) < 12 )); then
      say "DISK GUARD: free $(disk_gib) GiB < 12: stopping the F15 training"; echo "disk below 12 GiB" > "$M/f15_disk_stop"
      pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f15'; break
    fi; sleep 60; done ) & GUARD=$!
# early watch: the switch must announce itself in the training log before step 200, otherwise this is not F15
( until f15py; do sleep 2; [[ -f $M/train_f15_stopped ]] && exit 0; done
  until grep -qE 'step:200 ' "$LOGS/train_f15.log" 2>/dev/null; do f15py || exit 0; sleep 5; done
  if grep -q 'HIDE STATE DIMS \[14, 15\] installed' "$LOGS/train_f15.log" && grep -q 'FK LOSS WEIGHT 15.369 installed' "$LOGS/train_f15.log"; then
    say "step 200 reached with both switches announced (hand-position loss 15.369, hidden state columns 14, 15): $(grep -oE 'step:200 .*' "$LOGS/train_f15.log" | tail -1 | cut -c1-110)"
  else
    say "STOPPED: a switch line is missing in train_f15.log at step 200: stopping the training"; echo "switch line missing" > "$M/f15_switch_missing"
    pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f15'
  fi ) & WATCH=$!
say "starting F15: HIDE_STATE_DIMS=14,15 on top of F10's command"
STEPS=50000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f10_r[23] ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE HIDE_STATE_DIMS=14,15 CHAIN_HOLD=1 \
  bash "$S/full_train.sh" f15 "$DATA" "$CAP" "T3 T10" --policy.train_expert_only=false > "$LOGS/f15_train.out" 2>&1 < /dev/null
wait $WATCH 2>/dev/null
if [[ ! -f $M/train_f15_done ]]; then
  say "F15 training did NOT finish: $(grep STOPPED "$LOGS/f15_train.out" | tail -1 | cut -c1-240)"; finish_hold; exit 1
fi
# the saved model must carry the hidden columns, and nothing else changed against F10's saved normaliser
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
CHK=$(python - <<'PY' 2>&1 | tail -1
import torch
from pathlib import Path
from safetensors.torch import load_file
R = Path.home() / "vla_lab_runs"; n = "pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors"
a = load_file(str(R / "smolvla_f15/checkpoints/last" / n)); b = load_file(str(R / "smolvla_f10/checkpoints/050000" / n))
s = a["observation.state.std"]
other = [k for k in sorted(set(a) | set(b)) if k != "observation.state.std" and not (k in a and k in b and torch.equal(a[k].reshape(-1), b[k].reshape(-1)))]
ok = bool(torch.isinf(s[14:]).all()) and torch.equal(s[:14], b["observation.state.std"][:14]) and not other
print(("OK" if ok else "BAD") + f": state std[12:16] {s[12:].tolist()}, other statistics differing from F10: {other}")
PY
)
if [[ $CHK != OK* ]]; then
  sed -i '/^eval_f15_r1 /d' "$LOGS/eval_jobs.txt"
  say "STOPPED: the saved F15 normaliser is not what was intended ($CHK); its evaluations are taken out of the queue"; echo "$CHK" > "$M/f15_saved_check_failed"; finish_hold; exit 1
fi
say "F15 training finished; saved normaliser $CHK; T3 and T10 are queued (rule: T3 + T10 >= 67 -> the other eight)"
finish_hold
LOWER='^eval_f10_r[23] ' exec bash "$S/stage_finish.sh" f15 "T3 T10" eval_f10_r1 67 "T2 T9 T1 T7 T4 T5 T6 T8"
