#!/usr/bin/env bash
# H3 experiment data + training: the only intended change is where the T7 demonstrations grasp the drawer handle
# (ORACLE_T7_GRASP_DY=+0.055, i.e. commanded 4.5 cm left of the handle centre, in the zone where the hand reaches its
# target), plus the joint-space return to the baseline arm posture after the drawer (ORACLE_T7_POST_DRAWER_RESET=1)
# that the shifted grasp needs so the bowl phase runs as in the baseline. Same 50 seeds, 500 demonstrations,
# same merge order (T4 stays baseline), same training settings. The evaluation code is not touched.
#   setsid nohup bash ~/vla_lab_runs/scripts/h3_t7grasp55.sh > ~/vla_lab_runs/logs/h3_t7grasp55.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
BASE=~/datasets/vla_lab; EXP=~/datasets/vla_lab_exp
# Pull 0.200 (not the TA's 0.225): with this grasp the drawer follows the hand fully, so 0.200 ends at the
# baseline opening (0.201 at release, 0.19 final) and the bowl is placed where the baseline places it.
export ORACLE_T7_GRASP_DY=0.055 ORACLE_T7_GRASP_DZ=0 ORACLE_T7_POST_DRAWER_RESET=1 ORACLE_T7_PULL=0.200
unset ORACLE_T4_PULL
NAME=T7_grasp55
say() { echo "$(date '+%F %T') [H3] $*" | tee -a "$LOGS/h3_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/h3_pipeline.log"; }
# h2_result exists only once the H2 pipeline itself has ended; before that markers/h2_state belongs to H2.
finish() { echo "$1" > "$M/h3_state"; touch "$M/h3_finished"; if [[ -f $M/h2_result ]]; then echo done > "$M/h2_state"; fi; }
stop() { say "STOPPED at step $1: $2"; echo "$1: $2" > "$M/h3_stopped"; finish stopped; exit 1; }
avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
mkdir -p "$M"; echo pending > "$M/h3_state"
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop 0 "repository is not on branch team-exp"
say "start (pid $$): branch team-exp at $(git rev-parse --short HEAD); DY=$ORACLE_T7_GRASP_DY DZ=$ORACLE_T7_GRASP_DZ reset=$ORACLE_T7_POST_DRAWER_RESET pull=$ORACLE_T7_PULL"
# Keep the evaluation scheduler in its one-light-slot mode from the end of the H2 training until this pipeline
# is over (it only looks at markers/h2_state): a heavy evaluation must not start between the two trainings.
( while [[ $(cat "$M/h2_state" 2>/dev/null) == active ]]; do sleep 2; done
  cat "$M/h2_state" > "$M/h2_result" 2>/dev/null
  [[ -f $M/h3_finished ]] || echo active > "$M/h2_state" ) &

# ---- collection (may overlap the H2 training if memory allows; one simulator of ours at a time)
OUTD=$EXP/$NAME/oracle
n=0
while (( $(avail_gib) < 8 )) || pgrep -f 'collect_oracl[e].py' > /dev/null; do
  (( n++ % 10 == 0 )) && say "collection waits: MemAvailable $(avail_gib) GiB (needs 8) or another collection is running"
  sleep 60
done
say "collecting T7 x 50 into $OUTD (MemAvailable $(avail_gib) GiB)"
./vla_lab/collect_oracle.sh --task T7 --num-demos 50 --seed-start 0 --output "$OUTD" < /dev/null >> "$LOGS/h3_collect_$NAME.log" 2>&1
summ=$(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['attempts'],d['saved'],d['seeds'],d['failures_by_stage'])" "${OUTD}_raw/oracle_summary.json" 2>&1)
say "collection: attempts saved seeds failures = $summ"
[[ $summ == "50 50 [0, 49] {}" ]] || stop 3 "collection is not 50/50 on seeds 0..49 ($summ)"
# every demonstration against the baseline demonstration of the same seed
pass=0; : > "$LOGS/h3_demo_checks.txt"
for s in $(seq 0 49); do
  if python "$S/h3_trial_check.py" "${OUTD}_raw" "$s" >> "$LOGS/h3_demo_checks.txt" 2>&1; then pass=$((pass+1)); fi
done
say "demonstration check against the baseline (same seed): $pass/50 pass (details: h3_demo_checks.txt)"
(( pass == 50 )) || stop 3 "only $pass/50 demonstrations pass the check"
say "drawer phase identical across seeds: $(python - "${OUTD}_raw" <<'PY' 2>&1
import json, sys, numpy as np
from pathlib import Path
root = Path(sys.argv[1]); acts = []
for l in (root / "oracle_attempts.jsonl").read_text().splitlines():
    a = json.loads(l)
    if not a.get("raw"): continue
    ep = root / a["raw"]; m = json.loads((ep / "episode.json").read_text()); z = np.load(ep / "trajectory.npz")
    la = [m["joint_names"].index(f"left_arm_{i}") for i in range(7)]
    acts.append(z["action"][:150, la])
acts = np.array(acts); print(bool((np.ptp(acts, axis=0) == 0).all()), "(max spread over the first 150 steps %.2e rad)" % np.ptp(acts, axis=0).max())
PY
)"
./export_dataset.sh --output "$OUTD" --format rby1 --validate < /dev/null >> "$LOGS/h3_export_$NAME.log" 2>&1
val=$(python - "$EXP/$NAME/validation.json" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match")}))
PY
)
say "export: $val"
[[ $val == VALID* ]] || stop 3 "converted dataset did not validate"

# ---- merge: baseline T1..T6, new T7, baseline T8..T10 (T4 stays baseline)
MERGED=$EXP/merged/RBY1-T1-T10-T7grasp55
[[ -e $MERGED ]] && stop 4 "$MERGED already exists; not touching it"
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$BASE/T2/oracle" "$BASE/T3/oracle" "$BASE/T4/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" "$OUTD" "$BASE/T8/oracle" "$BASE/T9/oracle" "$BASE/T10/oracle" \
    --output "$MERGED" < /dev/null > "$LOGS/h3_merge.log" 2>&1
line=$(grep -E '^MERGED .* 500 episodes, .* 10 tasks' "$LOGS/h3_merge.log" | tail -1)
[[ -n $line ]] || stop 4 "merge without a 'MERGED ... 500 episodes ... 10 tasks' line (see h3_merge.log)"
say "$line"
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED" < /dev/null > "$LOGS/dataset_summary_${NAME}.txt" 2>&1
say "summary: $(grep -E '^T7 ' "$LOGS/dataset_summary_${NAME}.txt" | tr -s ' ') | $(grep '^total' "$LOGS/dataset_summary_${NAME}.txt")"

# ---- training: only after the H2 training is over
while pgrep -f 'train_smolvl[a].py' > /dev/null || [[ ! -f $M/h2_result ]]; do sleep 30; done
sleep 5; echo active > "$M/h2_state"; echo active > "$M/h3_state"
TRAIN=$RUNS/smolvla_t7grasp55
[[ -e $TRAIN ]] && stop 5 "$TRAIN already exists; not touching it"
say "training start (dataset $MERGED; H2 pipeline ended with state '$(cat "$M/h2_result")')"
t0=$(date +%s)
VLA_DATASET_ROOT=$MERGED python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_t7grasp55.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$TRAIN" < /dev/null > "$LOGS/train_t7grasp55.log" 2>&1
rc=$?
mins=$(( ($(date +%s)-t0)/60 ))
grep -q 'End of training' "$LOGS/train_t7grasp55.log" || stop 5 "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_t7grasp55.log" | tail -1 | cut -c1-200)"
say "training done in ${mins} min: $(grep -E '^PEAK' "$LOGS/train_t7grasp55.log" | tail -1) | $(grep -E '^VRAM ' "$LOGS/train_t7grasp55.log" | tail -1 | cut -c1-200) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOGS/train_t7grasp55.log" | tail -1 | cut -c1-80)"
finish done
