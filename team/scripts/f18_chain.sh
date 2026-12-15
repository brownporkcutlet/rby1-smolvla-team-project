#!/usr/bin/env bash
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
L=$LOGS/f18; mkdir -p "$L" "$LOGS/f1"
W=$EXP/woojin_t3side; SIDE=$W/datasets/T3_side_grasp
MERGED=$EXP/merged/RBY1-T1-T10-f18-t3side750; TABLE=$LOGS/f1/fk_table_f18.npz
say() { echo "$(date '+%F %T') [f18] $*" | tee -a "$LOGS/exp_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/f18_stopped"; exit 1; }
disk() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
[[ -e $RUNS/smolvla_f18 ]] && stop "smolvla_f18 exists; not touching it"
say "start (pid $$), disk free $(disk) GiB"
cp -p "$LOGS/eval_jobs.txt" "$LOGS/eval_jobs.before_f18.txt" 2>/dev/null
grep -v '^eval_f16' "$LOGS/eval_jobs.before_f18.txt" > "$LOGS/eval_jobs.txt" 2>/dev/null || true
pkill -f 'eval_smolvla.*eval_f16_r' && say "running F16 evaluation stopped" || true
if [[ ! -f $SIDE/meta/info.json ]]; then
  rm -rf "$W"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/woojin0104/isaaclab_lightwheel_smolvla "$W" > "$L/clone.log" 2>&1 \
    && git -C "$W" sparse-checkout set datasets/T3_side_grasp >> "$L/clone.log" 2>&1 || stop "clone failed (see $L/clone.log)"
fi
python - "$BASE/T3/oracle" "$SIDE" <<'PY' || stop "the side-grasp set does not match our data format (see above)"
import json, sys
a, b = [json.load(open(p + "/meta/info.json")) for p in sys.argv[1:]]
bad = [f"{k}: {a[k]} vs {b[k]}" for k in ("codebase_version", "fps", "robot_type") if a[k] != b[k]]
bad += [f"feature {k}: {a['features'].get(k)} vs {b['features'].get(k)}" for k in set(a["features"]) | set(b["features"]) if a["features"].get(k) != b["features"].get(k)]
if b["total_episodes"] != 50: bad.append(f"episodes {b['total_episodes']}")
print("\n".join(bad) or "side-grasp set: 50 episodes, same format as ours"); sys.exit(1 if bad else 0)
PY
if [[ ! -e $MERGED ]] && (( $(disk) < 23 )); then
  du -sh "$RUNS"/smolvla_f15 "$RUNS"/smolvla_f17 "$RUNS"/diag_* "$EXP"/_check 2>/dev/null
  stop "disk free $(disk) GiB < 23 GiB needed (sizes above)"
fi
cd ~/lightwheel_rby1_transfer
if [[ ! -e $MERGED ]]; then
  ionice -c3 ./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$EXP/T1_extra50/oracle" "$BASE/T2/oracle" "$EXP/T2_extra50/oracle" "$SIDE" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" \
             "$EXP/T7_grasp55/oracle" "$EXP/T7g55_extra50/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$EXP/T9_extra50/oracle" "$BASE/T10/oracle" "$EXP/T10_measure50/oracle" \
    --output "$MERGED" < /dev/null > "$L/merge.log" 2>&1
fi
line=$(grep -E "^MERGED .* 750 episodes, .* 10 tasks" "$L/merge.log" | tail -1)
[[ -n $line ]] || stop "merge without a 'MERGED ... 750 episodes ... 10 tasks' line (see $L/merge.log)"
say "$line"
[[ -f $TABLE ]] || python "$S/fk_table.py" "$MERGED" "$TABLE" > "$L/fk_table.out" 2>&1 || stop "Jacobian table failed (see $L/fk_table.out)"
say "Jacobian table ready, disk free $(disk) GiB"
( while kill -0 $$ 2>/dev/null; do
    if (( $(disk) < 12 )); then say "DISK GUARD: free $(disk) GiB < 12: stopping the F18 training"; pkill -f '^[^ ]*python[^ ]* .*train_screen\.py .*smolvla_f18'; break; fi
    sleep 60; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
unset UNFREEZE_VISION_LAST
STEPS=100000 MIN_DISK_GIB=15 STAGE1_BEFORE='^eval_f16' TRAIN_PY=$S/train_screen.py FK_LOSS_WEIGHT=15.369 FK_TABLE_FILE=$TABLE \
  bash "$S/full_train.sh" f18 "$MERGED" 9.5 "T3 T10 T9 T2 T1 T7 T4 T5 T6 T8" --policy.train_expert_only=false > "$LOGS/f18_train.out" 2>&1 < /dev/null
[[ -f $M/train_f18_done ]] || stop "training did not finish: $(grep STOPPED "$LOGS/f18_train.out" | tail -1 | cut -c1-200)"
pgrep -f 'eval_jobs14\.sh' > /dev/null || { setsid nohup bash "$S/eval_jobs14.sh" >> "$LOGS/eval_jobs14.out" 2>&1 < /dev/null & }
say "F18 training finished; its ten evaluations are queued (results: ~/vla_lab_runs/eval_f18_r1)"
