#!/usr/bin/env bash
# After the F2 training: calibrate lambda of the hand-position loss on the GPU (100 batches, final model), then start the F1 full
# training. New evaluations are held from the last minute of F2 until the F1 training has started, so that the GPU never has
# a training and two evaluations at once; the hold is released by this script itself (also when it fails).
#   setsid nohup bash ~/vla_lab_runs/scripts/f1_chain.sh > ~/vla_lab_runs/logs/f1/chain.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/f1; M=$LOGS/markers; S=$RUNS/scripts
TABLE=$L/fk_table_combo.npz; DATA=~/datasets/vla_lab_exp/merged/RBY1-T1-T10-T4pull20-T7grasp55
say() { echo "$(date '+%F %T') [f1-chain] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
say "start (pid $$): waits for the end of the F2 training"
until (( $(grep -c 'step:' "$LOGS/train_f2vlm.log" 2>/dev/null) >= 249 )) || [[ -f $M/train_f2vlm_done || -f $M/train_f2vlm_stopped ]]; do sleep 15; done
touch "$RUNS/NO_NEXT_EVAL"; HELD=1; say "new evaluations held until the F1 training has started"
until [[ -f $M/train_f2vlm_done || -f $M/train_f2vlm_stopped ]]; do sleep 5; done
while pgrep -f 'train_smolvl[a].py|train_scree[n].py' > /dev/null; do sleep 3; done
cd "$S"
FK_DEVICE=cuda nice -n 5 python fk_check.py "$TABLE" 100 > "$L/fk_calibration.log" 2>&1
LAM=$(grep -oE '^LAMBDA [0-9.]+' "$L/fk_calibration.log" | awk '{print $2}')
say "calibration: $(grep -E '^CHECK' "$L/fk_calibration.log" | grep -oE 'bit-identical to \(a\): [A-Za-z]+|RESULT [A-Z]+' | tr '\n' ' ') | $(grep -E '^CALIBRATION' "$L/fk_calibration.log" | cut -c1-260)"
[[ $LAM =~ ^[0-9.]+$ ]] || { say "STOPPED: no lambda from the calibration (see f1/fk_calibration.log)"; echo "no lambda" > "$M/train_f1fk_stopped"; exit 1; }
echo "$LAM" > "$L/lambda.txt"
TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=$LAM FK_TABLE_FILE=$TABLE bash "$S/full_train.sh" f1fk "$DATA" 7.0 "T10 T3" > "$LOGS/f1fk_train.out" 2>&1 < /dev/null &
TP=$!
until grep -q "training start\|STOPPED" "$LOGS/f1fk_train.out" 2>/dev/null; do sleep 5; done
sleep 60
release; say "F1 training $(grep -q 'training start' "$LOGS/f1fk_train.out" && echo started || echo 'did NOT start') with lambda $LAM; evaluation hold released"
wait $TP
