#!/usr/bin/env bash
# F17 = F12's command (demo800, VLM trained, hand-position loss 15.369, 100,000 steps) + UNFREEZE_VISION_LAST=1 (F16's switch).
# One factor against F12: the last vision-encoder layer is trained too. NOT started by anything else: run by hand after a go-ahead.
#   setsid nohup bash ~/vla_lab_runs/scripts/f17_start.sh > ~/vla_lab_runs/logs/f17_start.out 2>&1 < /dev/null &
# full_train.sh sets the one-simulator hold itself, waits until at most one evaluation runs and the GPU is below 6.5 GB, trains under a
# torch cap of 10.2 GiB (F16 with the same switch: process 9,666 MiB, total with one evaluation at most 14,905 MiB), and queues T3 and T10
# ahead of the F12 third round / F16 / F10 jobs when it ends; then stage_finish.sh applies the rule T3 + T10 >= 76. An early watcher stops the run if step 300 lacks a switch line or the GPU total passed 16,000 MiB.
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
DATA=~/datasets/vla_lab_exp/merged/RBY1-T1-T10-demo800; TABLE=$LOGS/f1/fk_table_demo800.npz
say() { echo "$(date '+%F %T') [f17] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
[[ -e $RUNS/smolvla_f17 ]] && { say "STOPPED: smolvla_f17 already exists"; exit 1; }
pgrep -f '^[^ ]*python[^ ]* .*(train_smolvla|train_screen)\.py' > /dev/null && { say "STOPPED: another training is running"; exit 1; }
say "start (pid $$): F12's command + UNFREEZE_VISION_LAST=1, 100,000 steps"
( while ! grep -qE 'step:300 ' "$LOGS/train_f17.log" 2>/dev/null; do
    sleep 20; [[ -f $M/train_f17_stopped ]] && exit 0
  done
  ok=1
  grep -q 'UNFREEZE VISION LAST 1 installed' "$LOGS/train_f17.log" || ok=0
  grep -q 'FK LOSS WEIGHT 15.369 installed' "$LOGS/train_f17.log" || ok=0
  tot=$(awk -F, 'NR>1 && $2+0>m {m=$2+0} END {print m+0}' "$RUNS/vram_train_f17.csv" 2>/dev/null)
  if (( ok == 0 )) || (( ${tot:-0} > 16000 )); then
    say "step 300: switch lines ok=$ok, GPU total max ${tot:-?} MiB -> stopping F17"
    pkill -f '^[^ ]*python[^ ]* .*train_screen\.py.*smolvla_f17' || true
  else
    say "step 300 passed: both switch lines present, GPU total max $tot MiB | $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$LOGS/train_f17.log" | tail -1) | $(grep -E 'step:300 ' "$LOGS/train_f17.log" | tail -1 | grep -oE 'step:300 .*' | cut -c1-110)"
  fi ) &
STEPS=100000 MIN_DISK_GIB=13 STAGE1_BEFORE='^eval_(f12_r3|f16_r1|f10_r[23]) ' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE UNFREEZE_VISION_LAST=1 \
  bash "$S/full_train.sh" f17 "$DATA" 10.2 "T3 T10" --policy.train_expert_only=false > "$LOGS/f17_train.out" 2>&1 < /dev/null
wait
if [[ ! -f $M/train_f17_done ]]; then say "F17 did not finish: $(grep STOPPED "$LOGS/f17_train.out" | tail -1 | cut -c1-240)"; exit 1; fi
say "F17 training finished; T3 and T10 are queued (pre-registered 52-23: T3 + T10 >= 76 -> the other eight; total >= 464 with T4 >= 44, T7 >= 26 -> replaces F12)"
LOWER='^eval_(f12_r3|f16_r1|f10_r[23]) ' exec bash "$S/stage_finish.sh" f17 "T3 T10" eval_f12_r1 76 "T2 T9 T1 T7 T4 T5 T6 T8"
