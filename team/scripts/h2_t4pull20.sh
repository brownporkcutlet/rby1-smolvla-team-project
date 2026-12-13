#!/usr/bin/env bash
# H2 experiment data + training: the only changed factor is how far the oracle pulls the T4 drawer
# (0.14 m -> 0.20 m, via ORACLE_T4_PULL on branch team-exp). Same 50 seeds, same demonstration count,
# same merge order, same training settings as the baseline. The evaluation code is not touched.
#   setsid nohup bash ~/vla_lab_runs/scripts/h2_t4pull20.sh > ~/vla_lab_runs/logs/h2_t4pull20.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
BASE=~/datasets/vla_lab; EXP=~/datasets/vla_lab_exp
say() { echo "$(date '+%F %T') [H2] $*" | tee -a "$LOGS/h2_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/h2_pipeline.log"; }
stop() { say "STOPPED at step $1: $2"; echo stopped > "$M/h2_state"; echo "$1: $2" > "$M/h2_stopped"; exit 1; }
first_attempt() { python - "$1" <<'PY'
import json, sys
a = json.loads(open(sys.argv[1] + "/oracle_attempts.jsonl").readline())
print("OK" if a.get("saved") and not a.get("self_contacts") else "BAD", "saved", a.get("saved"), "frames", a.get("frames"),
      "self_contacts", a.get("self_contacts"), "failure_stage", a.get("failure_stage"))
PY
}
mkdir -p "$M" "$EXP/_check"
echo active > "$M/h2_state"      # the evaluation scheduler runs one light slot while this is active
say "start (pid $$): waiting for the baseline r1 tables"
until [[ -f $M/stage_eval_done ]]; do
  [[ -f $M/rebalance_stopped ]] && stop 0 "baseline r1 evaluation stopped"
  sleep 30
done
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop 0 "repository is not on branch team-exp"
say "branch team-exp at $(git rev-parse --short HEAD); oracle switch: $(grep -n 'ORACLE_T4_PULL' vla_lab/scripts/oracle.py | head -1 | cut -c1-90)"

# ---- 1. default value reproduces the baseline T4 demonstration
unset ORACLE_T4_PULL
D0=$EXP/_check/T4_default/oracle
if [[ ! -f ${D0}_raw/oracle_attempts.jsonl ]]; then
  ./vla_lab/collect_oracle.sh --task T4 --num-demos 1 --seed-start 0 --max-attempts 1 --output "$D0" < /dev/null > "$LOGS/h2_check_default.log" 2>&1
fi
[[ -f ${D0}_raw/oracle_attempts.jsonl ]] || stop 1 "default-value check demonstration was not collected (see h2_check_default.log)"
cmp_out=$(python "$S/h2_tools.py" compare "${D0}_raw" 0 "$BASE/T4/oracle_raw_meta" 0 2>&1); rc=$?
echo "$cmp_out" >> "$LOGS/h2_pipeline.log"
say "1. default value vs baseline T4 seed 0: $(echo "$cmp_out" | tail -1)"
(( rc == 0 )) || stop 1 "the default oracle no longer reproduces the baseline T4 demonstration"

# ---- 2. one trial demonstration with the longer pull (0.20, then 0.18 if needed)
PULL=""
for v in 0.20 0.18; do
  name=T4_pull${v#0.}
  DT=$EXP/_check/$name/oracle
  if [[ ! -f ${DT}_raw/oracle_attempts.jsonl ]]; then
    ORACLE_T4_PULL=$v ./vla_lab/collect_oracle.sh --task T4 --num-demos 1 --seed-start 0 --max-attempts 1 --output "$DT" < /dev/null > "$LOGS/h2_check_$name.log" 2>&1
  fi
  [[ -f ${DT}_raw/oracle_attempts.jsonl ]] || { say "2. trial with pull $v produced no attempt record (see h2_check_$name.log)"; continue; }
  res=$(first_attempt "${DT}_raw")
  say "2. trial pull $v: $res"
  if [[ $res == OK* ]]; then
    python "$S/h2_tools.py" metrics "${DT}_raw" >> "$LOGS/h2_pipeline.log" 2>&1
    say "2. trial pull $v metrics: $(python "$S/h2_tools.py" metrics "${DT}_raw" 2>&1 | grep '^JSON' | cut -c6-)"
    PULL=$v; break
  fi
done
[[ -n $PULL ]] || stop 2 "neither 0.20 nor 0.18 gave a clean demonstration; full collection not started"
NAME=T4_pull${PULL#0.}
echo "$PULL" > "$LOGS/h2_pull_value.txt"

# ---- 3. the 50 demonstrations (same seeds 0..49), conversion + validation
OUTD=$EXP/$NAME/oracle
say "3. collecting T4 x 50 with ORACLE_T4_PULL=$PULL into $OUTD"
ORACLE_T4_PULL=$PULL ./vla_lab/collect_oracle.sh --task T4 --num-demos 50 --seed-start 0 --output "$OUTD" < /dev/null >> "$LOGS/h2_collect_$NAME.log" 2>&1
summ=$(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['attempts'],d['saved'],d['seeds'],d['failures_by_stage'])" "${OUTD}_raw/oracle_summary.json" 2>&1)
say "3. collection: attempts saved seeds failures = $summ"
[[ $summ == "50 50 [0, 49] {}" ]] || stop 3 "collection is not 50/50 on seeds 0..49 ($summ)"
./export_dataset.sh --output "$OUTD" --format rby1 --validate < /dev/null >> "$LOGS/h2_export_$NAME.log" 2>&1
val=$(python - "$EXP/$NAME/validation.json" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match")}))
PY
)
say "3. export: $val"
[[ $val == VALID* ]] || stop 3 "converted dataset did not validate"
{ echo "== $NAME (ORACLE_T4_PULL=$PULL), need >= 0.1148 m, source ${OUTD}_raw"; python "$S/h2_tools.py" metrics "${OUTD}_raw" | grep -v '^JSON'; } >> "$LOGS/demo_margin.txt" 2>&1
say "3. demonstration metrics: $(python "$S/h2_tools.py" metrics "${OUTD}_raw" 2>&1 | grep -E 'drawer_max|drawer_final|release_minus_cross|frames' | tr -s ' ' | tr '\n' ';')"

# ---- 4. merge: T1-T3 baseline, new T4, T5-T10 baseline (same order as the baseline merge)
MERGED=$EXP/merged/RBY1-T1-T10-${NAME/_/}
[[ -e $MERGED ]] && stop 4 "$MERGED already exists; not touching it"
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$BASE/T2/oracle" "$BASE/T3/oracle" "$OUTD" "$BASE/T5/oracle" "$BASE/T6/oracle" "$BASE/T7/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$BASE/T10/oracle" \
    --output "$MERGED" < /dev/null > "$LOGS/h2_merge.log" 2>&1
line=$(grep -E '^MERGED .* 500 episodes, .* 10 tasks' "$LOGS/h2_merge.log" | tail -1)
[[ -n $line ]] || stop 4 "merge without a 'MERGED ... 500 episodes ... 10 tasks' line (see h2_merge.log)"
say "4. $line"
./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED" < /dev/null > "$LOGS/dataset_summary_${NAME}.txt" 2>&1
say "4. summary: $(grep -E '^T4 ' "$LOGS/dataset_summary_${NAME}.txt" | tr -s ' ') | $(grep '^total' "$LOGS/dataset_summary_${NAME}.txt")"

# ---- 5. training, identical settings to the baseline
TRAIN=$RUNS/smolvla_t4pull20
[[ -e $TRAIN ]] && stop 5 "$TRAIN already exists; not touching it"
say "5. training start (dataset $MERGED)"
t0=$(date +%s)
VLA_DATASET_ROOT=$MERGED python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_t4pull20.csv" -- \
    ./vla_lab/train_smolvla.sh --output_dir "$TRAIN" < /dev/null > "$LOGS/train_t4pull20.log" 2>&1
rc=$?
mins=$(( ($(date +%s)-t0)/60 ))
grep -q 'End of training' "$LOGS/train_t4pull20.log" || stop 5 "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_t4pull20.log" | tail -1 | cut -c1-200)"
[[ -d $TRAIN/checkpoints/last/pretrained_model ]] || stop 5 "no checkpoints/last/pretrained_model"
say "5. training done in ${mins} min: $(grep -E '^PEAK' "$LOGS/train_t4pull20.log" | tail -1) | $(grep -E '^VRAM ' "$LOGS/train_t4pull20.log" | tail -1 | cut -c1-200) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOGS/train_t4pull20.log" | tail -1 | cut -c1-80)"
echo done > "$M/h2_state"
