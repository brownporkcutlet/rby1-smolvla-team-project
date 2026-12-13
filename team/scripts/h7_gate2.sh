#!/usr/bin/env bash
# H7 gate 2 (diagnostic, never a submission): after the T3 recovery demonstrations are collected and validated,
#  1) merge = the final model's training set with only T3 replaced, 2) compare the normalisation statistics with that set,
#  3) 3,000-step continued training from the final model (the settings of screening S0; only the data differ),
#  4) queue the T3 evaluation of the H7 model (the S0 control evaluation is queued separately).
#   setsid nohup bash ~/vla_lab_runs/scripts/h7_gate2.sh > ~/vla_lab_runs/logs/h7/gate2.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
export HF_HUB_OFFLINE=1
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h7; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
START=$RUNS/smolvla_t4pull20_t7grasp55/checkpoints/last; REF=$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55
NAME=T3_recover50; MERGED=$EXP/merged/RBY1-T1-T10-T4pull20-T7grasp55-T3recover; OUT=$RUNS/diag_h7_recover
mkdir -p "$L"
say() { echo "$(date '+%F %T') [H7-gate2] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/h7_gate2_stopped"; mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)" 2>/dev/null; exit 1; }
gpu() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }
nev() { pgrep -fc 'eval_smolvl[a].py --task' || true; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
cd ~/lightwheel_rby1_transfer
say "start (pid $$): waits for the $NAME collection"
until [[ -f $M/collect_${NAME}_done || -f $M/collect_${NAME}_stopped ]]; do sleep 60; done
[[ -f $M/collect_${NAME}_done ]] || stop "collection stopped: $(cat "$M/collect_${NAME}_stopped")"
python "$S/h7_demo_check.py" "$EXP/$NAME" > "$L/collect_check.txt" 2>&1; rc=$?
say "demonstration check (exit $rc): $(grep -c PASS "$L/collect_check.txt") PASS, $(grep -c FAIL "$L/collect_check.txt") FAIL | $(grep '^SUMMARY' "$L/collect_check.txt" | cut -c1-600)"
# 16:03 this stopped the chain: the check counts the 6 skipped (not saved) seeds as FAIL, and 4 saved demonstrations were
# flagged (3 with a transient touch of the bottle during the approach, back in place by frame 50; 1 with the hand still
# settling 0.33 cm at frames 50..53). Reviewed by hand at 17:05 and recorded in logs/predictions_h7_recovery.md: the 50
# demonstrations are used as collected for this diagnostic.
[[ -f $M/h7_collect_reviewed ]] || { (( rc == 0 )) || stop "a collected demonstration does not pass h7_demo_check.py (see h7/collect_check.txt)"; }
(( $(disk_gib) >= 30 )) || stop "disk free $(disk_gib) GiB before the merge"
if [[ ! -f $M/h7_merge_done ]]; then
  [[ -e $MERGED ]] && stop "$MERGED exists without a done marker: not touching it"
  ./run_python.sh vla_lab/scripts/merge_datasets.py \
      --inputs "$BASE/T1/oracle" "$BASE/T2/oracle" "$EXP/$NAME/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$BASE/T10/oracle" \
      --output "$MERGED" < /dev/null > "$L/merge.log" 2>&1
  line=$(grep -E "^MERGED .* 500 episodes, .* 10 tasks" "$L/merge.log" | tail -1)
  [[ -n $line ]] || stop "merge without a 'MERGED ... 500 episodes ... 10 tasks' line (see h7/merge.log)"
  say "$line"; touch "$M/h7_merge_done"
fi
st=$(python - "$REF" "$MERGED" <<'PY' 2>&1
import json, sys
import numpy as np
a, b = (json.load(open(f"{p}/meta/stats.json")) for p in sys.argv[1:3])
worst_m = worst_s = 0.0; where = ""
for k in ("action", "observation.state"):
    ma, sa, mb, sb = (np.array(x) for x in (a[k]["mean"], a[k]["std"], b[k]["mean"], b[k]["std"]))
    ok = sa > 1e-6
    dm = np.abs(mb - ma)[ok] / sa[ok]; ds = np.abs(sb[ok] / sa[ok] - 1)
    if dm.max() > worst_m: worst_m = float(dm.max()); where = f"{k}[{int(np.where(ok)[0][dm.argmax()])}]"
    worst_s = max(worst_s, float(ds.max()))
print(("SAME" if worst_m <= 0.05 and worst_s <= 0.05 else "DIFFERENT"), f"largest mean shift {worst_m:.4f} sd at {where}, largest sd change {100*worst_s:.2f}% (action and state, against the final model's training set)")
PY
)
say "normalisation statistics: $st"
[[ $st == SAME* ]] || stop "normalisation statistics differ by more than 0.05 sd / 5%: decide by hand before training"
touch "$M/train_pending"
n=0
while (( $(nev) > 1 )) || (( $(gpu) > 9200 )) || pgrep -f 'train_smolvl[a].py|train_scree[n].py' > /dev/null; do
  (( n++ % 20 == 0 )) && say "training waits: evaluation simulators $(nev) (max 1), GPU used $(gpu) MiB (limit 9200)"; sleep 30
done
[[ -e $OUT ]] && stop "$OUT exists: not touching it"
say "training start (cap 7.0 GB, GPU used before $(gpu) MiB): 3,000 steps from the final model, data $MERGED"
t0=$(date +%s)
choom -n 500 -- python vla_lab/scripts/vram_monitor.py --out "$L/vram_train_H7.csv" -- \
  ./run_python.sh "$S/train_screen.py" --max-vram-gb 7.0 -- \
    --policy.path="$START/pretrained_model" --policy.device=cuda --policy.push_to_hub=false \
    --policy.scheduler_decay_steps=3000 --policy.scheduler_warmup_steps=120 \
    --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root="$MERGED" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 --steps=3000 --save_freq=1000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
    --output_dir="$OUT" < /dev/null > "$L/train_H7.log" 2>&1
rc=$?; mins=$(( ($(date +%s)-t0)/60 ))
pid=$(grep -oE 'VRAM_MONITOR child pid [0-9]+' "$L/train_H7.log" | grep -oE '[0-9]+$')
own=$(python - "$L/vram_train_H7.csv" "$pid" <<'PY' 2>/dev/null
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
res="$mins min | $own | $(grep -E '^PEAK' "$L/train_H7.log" | tail -1) | loss: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$L/train_H7.log" | sed -n '1p;10p;20p;$p' | sed -E 's/smpl.*loss:/loss /' | tr '\n' ';')"
mv "$M/train_pending" "$M/train_pending_released_$(date +%H%M%S)" 2>/dev/null
grep -q 'End of training' "$L/train_H7.log" || stop "training FAILED (rc=$rc): $res | $(grep -E 'OutOfMemory|out of memory|Error' "$L/train_H7.log" | tail -1 | cut -c1-200)"
say "training done: $res"
touch "$M/h7_train_done"
{ echo "eval_diagH7_r1 T3"; cat "$LOGS/eval_jobs.txt"; } > "$LOGS/eval_jobs.txt.h7" && mv "$LOGS/eval_jobs.txt.h7" "$LOGS/eval_jobs.txt"
echo 2 > "$RUNS/MAX_EVAL_LANES"
say "eval_diagH7_r1 T3 queued first; evaluation lanes 2"
touch "$M/h7_gate2_trained"
