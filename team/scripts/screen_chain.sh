#!/usr/bin/env bash
# Grasp screening S0 / S1 / S2: 3,000-step continued trainings from the final model on its own training set, then the
# offline tracking measurement on unseen layouts. Diagnostic models (diag_screen_*), never a submission.
#   setsid nohup bash ~/vla_lab_runs/scripts/screen_chain.sh > ~/vla_lab_runs/logs/screen/chain.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/screen; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
START=$RUNS/smolvla_t4pull20_t7grasp55/checkpoints/last; DATA=$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55
mkdir -p "$L"
say() { echo "$(date '+%F %T') [screen] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
gpu() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }
nev() { pgrep -fc 'eval_smolvl[a].py --task' || true; }
cd ~/lightwheel_rby1_transfer
train() {   # name cap max_evals gpu_limit [extra lerobot args...]   (environment of the caller is passed on)
  local name=$1 cap=$2 maxev=$3 lim=$4; shift 4
  local out=$RUNS/diag_screen_$name log=$L/train_$name.log n=0
  [[ -f $M/screen_${name}_done ]] && { say "$name already done"; return 0; }
  [[ -e $out ]] && { say "$name: $out exists without a done marker: not touching it"; return 1; }
  while (( $(nev) > maxev )) || (( $(gpu) > lim )) || pgrep -f 'train_smolvl[a].py|train_scree[n].py' > /dev/null; do
    (( n++ % 20 == 0 )) && say "$name waits: evaluation simulators $(nev) (max $maxev), GPU used $(gpu) MiB (limit $lim)"; sleep 30
  done
  say "$name training start (cap $cap GB, GPU used before $(gpu) MiB, extra: $* ${GRASP_LOSS_WEIGHT:+GRASP_LOSS_WEIGHT=$GRASP_LOSS_WEIGHT})"
  local t0; t0=$(date +%s)
  choom -n 500 -- python vla_lab/scripts/vram_monitor.py --out "$L/vram_$name.csv" -- \
    ./run_python.sh "$S/train_screen.py" --max-vram-gb "$cap" -- \
      --policy.path="$START/pretrained_model" --policy.device=cuda --policy.push_to_hub=false \
      --policy.scheduler_decay_steps=3000 --policy.scheduler_warmup_steps=120 \
      --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root="$DATA" \
      --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
      --batch_size=16 --steps=3000 --save_freq=1000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
      --output_dir="$out" "$@" < /dev/null > "$log" 2>&1
  local rc=$? mins=$(( ($(date +%s)-t0)/60 ))
  local pid; pid=$(grep -oE 'VRAM_MONITOR child pid [0-9]+' "$log" | grep -oE '[0-9]+$')
  local own; own=$(python - "$L/vram_$name.csv" "$pid" <<'PY' 2>/dev/null
import csv, sys
own = tot = 0
for r in csv.DictReader(open(sys.argv[1])):
    tot = max(tot, int(r["total_mib"]))
    for it in r["processes"].split():
        p, m = it.split(":")
        if p == sys.argv[2]: own = max(own, int(m))
print(f"training process peak {own} MiB, all GPU processes peak {tot} MiB")
PY
)
  local res="$mins min | $own | $(grep -E '^PEAK' "$log" | tail -1) | learnable $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$log" | tail -1) | loss: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$log" | sed -n '1p;10p;20p;$p' | sed -E 's/smpl.*loss:/loss /' | tr '\n' ';')"
  if grep -q 'End of training' "$log"; then say "$name training done: $res"; touch "$M/screen_${name}_done"; return 0; fi
  say "$name training FAILED (rc=$rc): $res | $(grep -E 'OutOfMemory|out of memory|Error' "$log" | tail -1 | cut -c1-200)"; return 1
}
say "chain start (pid $$)"
touch "$M/train_pending"
train S0 7.0 1 9200
GRASP_LOSS_WEIGHT=5 GRASP_WINDOW_FILE=$L/grasp_window_combo.npz train S1 7.0 1 9200
# S2 alone on the GPU: hold new evaluations, wait for the running one(s) to finish their task and for my collector to end
touch "$RUNS/NO_NEXT_EVAL"; say "S2: new evaluations held until S2 has run (running tasks are not interrupted)"
while pgrep -f 'collect_oracl[e].py|_prob[e].py' > /dev/null; do sleep 30; done
train S2 15.0 0 1500 --policy.train_expert_only=false || say "S2 did not finish within 15 GB: no smaller batch is tried"
mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)" 2>/dev/null
mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)" 2>/dev/null
say "trainings over; measurement waits for the T10 measurement set"
until [[ -f $M/collect_T10_measure50_done || -f $M/collect_T10_measure50_stopped ]]; do sleep 60; done
CK="combo_25K=$START"
for n in S0 S1 S2; do [[ -f $M/screen_${n}_done ]] && CK+=",${n}_1K=$RUNS/diag_screen_$n/checkpoints/001000,${n}_2K=$RUNS/diag_screen_$n/checkpoints/002000,${n}_3K=$RUNS/diag_screen_$n/checkpoints/003000"; done
SETS="T3_unseen=$EXP/T3_extra50/oracle|$EXP/T3_extra50/oracle_raw|T3|ketchup|left,T10_unseen=$EXP/T10_measure50/oracle|$EXP/T10_measure50/oracle_raw|T10|alphabet_soup|left"
OT_OUT=$L/offline OT_SETS="$SETS" OT_CKPTS="$CK" nice -n 19 python "$S/offline_tracking.py" run > "$L/offline_run.log" 2>&1
OT_OUT=$L/offline OT_SETS="$SETS" OT_CKPTS="$CK" nice -n 19 python "$S/offline_tracking.py" table 2>/dev/null | grep -v Warn > "$L/screen_tables.txt"
say "measurement written: $(grep -c '^| ' "$L/screen_tables.txt") table rows in screen/screen_tables.txt"
touch "$M/screen_done"
