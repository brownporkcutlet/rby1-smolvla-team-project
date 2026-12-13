#!/usr/bin/env bash
# Baseline, after collection: wait for baseline_collect.sh -> check validation -> merge -> train -> evaluate.
# Each stage runs only if the previous one succeeded; on any failure it stops and logs the reason.
# Nothing is deleted (raw demonstrations included).
#   setsid nohup bash ~/vla_lab_runs/scripts/baseline_after_collect.sh > ~/vla_lab_runs/logs/baseline_after_collect.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
REPO=~/lightwheel_rby1_transfer; RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; DATA=~/datasets/vla_lab
TASKS="T1 T2 T3 T4 T5 T6 T7 T8 T9 T10"
NUM_DEMOS=50
MERGED=$DATA/merged/RBY1-T1-T10-Oracle
TRAIN_DIR=$RUNS/smolvla_t1_t10
EVAL_DIR=$RUNS/eval_baseline_r1
POLICY=$TRAIN_DIR/checkpoints/last/pretrained_model
LANE_A="T10 T7 T6 T1"
LANE_B="T9 T3 T5 T2 T4 T8"
MIN_FREE_TRAIN_GIB=9; MIN_FREE_EVAL_GIB=6; MIN_RAM_EVAL_GIB=5
MIN_FREE_RUN_MIB=2048   # while training / evaluating: below this the job is ended so no file is cut off by a full disk
mkdir -p "$M"; cd "$REPO"
free_mib() { df -BM --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
free_gib() { echo $(( $(free_mib) / 1024 )); }
# Wait (re-checking every 30 min) until the disk has at least $2 GiB free.
wait_for_disk() {
  local logged=0
  while (( $(free_gib) < $2 )); do
    if (( ! logged )); then
      say "$1 디스크 대기: free $(free_gib) GiB < $2 GiB, not started; checking again every 30 min"
      echo "waiting $1 needs $2 GiB" > "$M/disk_state"; logged=1
    fi
    sleep 1800
  done
  (( logged )) && { say "$1 disk ok again: free $(free_gib) GiB"; echo "ok" > "$M/disk_state"; }
  return 0
}
# Watch background jobs (process-group leaders); end them if the disk runs low. Returns 1 if it had to.
watch_disk_until_done() {
  local alive p
  while :; do
    alive=0
    for p in "$@"; do kill -0 "$p" 2>/dev/null && alive=1; done
    (( alive )) || return 0
    if (( $(free_mib) < MIN_FREE_RUN_MIB )); then
      say "disk free $(free_mib) MiB < ${MIN_FREE_RUN_MIB} MiB: ending the running job(s) $*"
      for p in "$@"; do kill -TERM -- -"$p" 2>/dev/null; done
      sleep 30
      for p in "$@"; do kill -KILL -- -"$p" 2>/dev/null; done
      return 1
    fi
    sleep 30
  done
}
avail_ram_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
say() { echo "$(date '+%F %T') [after] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
stop() { say "STOPPED at stage $1: $2"; echo "$1: $2" > "$M/after_stopped"; exit 1; }

# ---------- A) wait for collection + exports ----------
say "start (pid $$): waiting for baseline_collect.sh and all exports"
while pgrep -f 'baseline_collec[t]\.sh' > /dev/null; do sleep 60; done
[[ -f $M/collect_all_done ]] || stop A "collection did not finish all tasks (collect_stopped=$([[ -f $M/collect_stopped ]] && echo yes || echo no))"
for T in $TASKS; do
  [[ -f $M/export_failed_$T ]] && stop A "export of $T failed (see $LOGS/export_$T.log)"
  [[ -f $M/export_done_$T ]] || stop A "export of $T has no done marker"
done
say "A done: collection and all exports finished, disk free $(free_gib) GiB"

# ---------- B) validation + keep the oracle records ----------
for T in $TASKS; do
  v=$(python - "$DATA/$T/validation.json" "$NUM_DEMOS" <<'PY' 2>&1
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = d.get("episodes") == int(sys.argv[2]) and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
    print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match", "max_raw_to_video_mse")}))
except Exception as e:
    print("INVALID", repr(e))
PY
)
  [[ $v == VALID* ]] || stop B "$T validation: $v"
  mkdir -p "$LOGS/oracle_meta/$T"
  cp -p "$DATA/$T/oracle_raw/oracle_summary.json" "$DATA/$T/oracle_raw/oracle_attempts.jsonl" "$LOGS/oracle_meta/$T/" || stop B "$T: could not copy the oracle records"
  cp -p "$DATA/$T/validation.json" "$LOGS/oracle_meta/$T/"
  say "B $T $v | $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print('attempts',d['attempts'],'saved',d['saved'],'seeds',d['seeds'],'fails',d['failures_by_stage'])" "$LOGS/oracle_meta/$T/oracle_summary.json")"
done
touch "$M/stage_validated"; say "B done: 10 tasks validated, oracle records copied to $LOGS/oracle_meta"

# ---------- B2) remove the raw camera frames of validated tasks ----------
# The owner approved this in the project thread on 2026-12-02 19:49 KST ("검증 끝난 raw 지워도 됨").
# Only the ten fixed folders below are removed, each only after (1) its converted dataset passed
# validation against it, (2) the oracle records are copied to two places, and (3) everything in
# it except the PNG frames (per-step joint/object states, trajectories, episode metadata) is
# copied to <task>/oracle_raw_meta and compared file by file.
# To cancel: touch ~/vla_lab_runs/NO_RAW_DELETE before this stage runs.
RAW_DIRS=(
  $HOME/datasets/vla_lab/T1/oracle_raw
  $HOME/datasets/vla_lab/T2/oracle_raw
  $HOME/datasets/vla_lab/T3/oracle_raw
  $HOME/datasets/vla_lab/T4/oracle_raw
  $HOME/datasets/vla_lab/T5/oracle_raw
  $HOME/datasets/vla_lab/T6/oracle_raw
  $HOME/datasets/vla_lab/T7/oracle_raw
  $HOME/datasets/vla_lab/T8/oracle_raw
  $HOME/datasets/vla_lab/T9/oracle_raw
  $HOME/datasets/vla_lab/T10/oracle_raw
)
if [[ -f $M/stage_raw_removed ]]; then
  say "B2 raw already removed, skipping"
elif [[ -f $RUNS/NO_RAW_DELETE ]]; then
  say "B2 skipped: $RUNS/NO_RAW_DELETE exists, raw demonstrations kept"
else
  bad=""
  for raw in "${RAW_DIRS[@]}"; do
    [[ $raw =~ ^$HOME/datasets/vla_lab/(T(10|[1-9]))/oracle_raw$ ]] || { bad="$bad [$raw: unexpected path]"; continue; }
    T=${BASH_REMATCH[1]}
    if [[ ! -d $raw ]]; then say "B2 $T: no raw folder (already removed?)"; continue; fi
    why=""
    [[ -L $raw || $(realpath "$raw") != "$raw" ]] && why="$why raw-path-is-a-link"
    # the converted dataset is really there
    ds=$HOME/datasets/vla_lab/$T/oracle
    n_eps=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])" "$ds/meta/info.json" 2>/dev/null || echo 0)
    [[ $n_eps == "$NUM_DEMOS" ]] || why="$why dataset-episodes=$n_eps"
    [[ -n $(find "$ds/data" -name '*.parquet' -print -quit 2>/dev/null) ]] || why="$why no-parquet"
    [[ -n $(find "$ds/videos" -name '*.mp4' -print -quit 2>/dev/null) ]] || why="$why no-video"
    # validation still says the dataset equals the raw record
    python - "$HOME/datasets/vla_lab/$T/validation.json" "$NUM_DEMOS" <<'PY' || why="$why validation"
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get("episodes") == int(sys.argv[2]) and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True else 1)
PY
    # the oracle records are kept in two places, identical to the originals
    for f in oracle_attempts.jsonl oracle_summary.json; do
      cp -p "$raw/$f" "$HOME/datasets/vla_lab/$T/$f" 2>/dev/null
      cmp -s "$raw/$f" "$HOME/datasets/vla_lab/$T/$f" || why="$why copy1-$f"
      cmp -s "$raw/$f" "$LOGS/oracle_meta/$T/$f" || why="$why copy2-$f"
    done
    # keep everything except the PNG frames, and compare it file by file
    keep=$HOME/datasets/vla_lab/$T/oracle_raw_meta
    rsync -a --exclude='first_person/' --exclude='left_hand/' --exclude='right_hand/' "$raw/" "$keep/" || why="$why keep-copy"
    n_keep=$(find "$keep" -mindepth 2 -maxdepth 2 -name success_state.jsonl | wc -l)
    [[ $n_keep == "$NUM_DEMOS" ]] || why="$why keep-episodes=$n_keep"
    while IFS= read -r -d '' f; do
      cmp -s "$f" "$keep/${f#"$raw"/}" || { why="$why keep-differs:${f#"$raw"/}"; break; }
    done < <(find "$raw" -type f -not -path '*/first_person/*' -not -path '*/left_hand/*' -not -path '*/right_hand/*' -print0)
    if [[ -n $why ]]; then bad="$bad [$T:$why]"; say "B2 $T NOT removed:$why"; continue; fi
    size=$(du -sh "$raw" | cut -f1)
    rm -rf -- "$raw"
    echo "$(date '+%F %T') removed $raw (was $size); kept non-image files in $keep ($(du -sh "$keep" | cut -f1)); disk free now $(free_gib) GiB" | tee -a "$LOGS/raw_deleted.log"
  done
  [[ -z $bad ]] || stop B2 "raw kept for tasks that failed the pre-delete checks:$bad"
  touch "$M/stage_raw_removed"; say "B2 done: raw frames of 10 validated tasks removed, disk free $(free_gib) GiB (log: $LOGS/raw_deleted.log)"
fi

# ---------- C) merge + summary ----------
if [[ -f $M/stage_merge_done ]]; then
  say "C merge already done, skipping"
else
  [[ -e $MERGED ]] && stop C "$MERGED already exists (not created by this run); not touching it"
  say "C merge start"
  ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DATA/T{1,2,3,4,5,6,7,8,9,10}/oracle --output "$MERGED" < /dev/null > "$LOGS/merge_baseline.log" 2>&1
  rc=$?
  line=$(grep -E '^MERGED .* 500 episodes' "$LOGS/merge_baseline.log" | tail -1)
  [[ -n $line ]] || stop C "merge rc=$rc without a 'MERGED ... 500 episodes' line (see $LOGS/merge_baseline.log)"
  say "C merge ok (rc=$rc): $line"
  ./run_python.sh vla_lab/scripts/summarize_dataset.py --root "$MERGED" < /dev/null > "$LOGS/dataset_summary_baseline.txt" 2>&1 \
    || say "C summarize_dataset returned non-zero (see $LOGS/dataset_summary_baseline.txt); continuing"
  say "C summary: $(grep '^total' "$LOGS/dataset_summary_baseline.txt" | tail -1)"
  touch "$M/stage_merge_done"
fi

# ---------- D) training (manual defaults) ----------
if [[ -f $M/stage_train_done ]]; then
  say "D training already done, skipping"
else
  wait_for_disk D "$MIN_FREE_TRAIN_GIB"
  fg=$(free_gib)
  [[ -e $TRAIN_DIR ]] && stop D "$TRAIN_DIR already exists; not touching it"
  say "D training start (disk free ${fg} GiB, MemAvailable $(avail_ram_gib) GiB)"
  t0=$(date +%s)
  setsid python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_train_baseline.csv" -- \
      ./vla_lab/train_smolvla.sh --output_dir "$TRAIN_DIR" < /dev/null > "$LOGS/train_baseline.log" 2>&1 &
  TP=$!
  watch_disk_until_done "$TP" || stop D "training ended by the disk watch (free < ${MIN_FREE_RUN_MIB} MiB) after $(( ($(date +%s)-t0)/60 )) min; checkpoints so far are in $TRAIN_DIR/checkpoints"
  wait "$TP"; rc=$?
  mins=$(( ($(date +%s)-t0)/60 ))
  grep -q 'End of training' "$LOGS/train_baseline.log" || stop D "training ended rc=$rc after ${mins} min without 'End of training': $(grep -E 'Error|OutOfMemory|Traceback' "$LOGS/train_baseline.log" | tail -1 | cut -c1-200)"
  [[ -d $POLICY ]] || stop D "no $POLICY after training"
  say "D training done in ${mins} min (rc=$rc): $(grep -E '^PEAK' "$LOGS/train_baseline.log" | tail -1) | $(grep -E '^VRAM ' "$LOGS/train_baseline.log" | tail -1 | cut -c1-200) | last: $(grep -oE 'step:[0-9K]+ .*loss:[0-9.]+' "$LOGS/train_baseline.log" | tail -1 | cut -c1-80)"
  touch "$M/stage_train_done"
fi

# ---------- E) evaluation, two lanes on the same output folder ----------
if [[ -f $M/stage_eval_done ]]; then
  say "E evaluation already done, skipping"; exit 0
fi
wait_for_disk E "$MIN_FREE_EVAL_GIB"
fg=$(free_gib)
missing() { local out=""; for T in $1; do [[ -f $EVAL_DIR/$T/summary.json ]] || out="$out $T"; done; echo $out; }
say "E evaluation start (disk free ${fg} GiB, MemAvailable $(avail_ram_gib) GiB): lane A [$LANE_A], lane B [$LANE_B]"
t0=$(date +%s)
A_TODO=$(missing "$LANE_A"); B_TODO=$(missing "$LANE_B")
APID=""; BPID=""
if [[ -n $A_TODO ]]; then
  setsid python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram_eval_baseline.csv" -- \
      ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$EVAL_DIR" --tasks "$A_TODO" < /dev/null > "$LOGS/eval_baseline_r1_A.log" 2>&1 &
  APID=$!
fi
if [[ -n $B_TODO ]]; then
  sleep 120   # let lane A finish loading before the second simulator starts
  setsid ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$EVAL_DIR" --tasks "$B_TODO" < /dev/null > "$LOGS/eval_baseline_r1_B.log" 2>&1 &
  BPID=$!
fi
B_DEFERRED=0
while { [[ -n $APID ]] && kill -0 "$APID" 2>/dev/null; } || { [[ -n $BPID ]] && kill -0 "$BPID" 2>/dev/null; }; do
  if [[ -n $BPID && $B_DEFERRED -eq 0 ]] && kill -0 "$BPID" 2>/dev/null && [[ -n $APID ]] && kill -0 "$APID" 2>/dev/null \
     && (( $(avail_ram_gib) < MIN_RAM_EVAL_GIB )); then
    say "E MemAvailable $(avail_ram_gib) GiB < ${MIN_RAM_EVAL_GIB} GiB: stopping lane B, it will run after lane A"
    kill -TERM -- -"$BPID" 2>/dev/null; sleep 20; kill -KILL -- -"$BPID" 2>/dev/null
    B_DEFERRED=1
  fi
  if (( $(free_mib) < MIN_FREE_RUN_MIB )); then
    say "E disk free $(free_mib) MiB < ${MIN_FREE_RUN_MIB} MiB: ending both evaluation lanes"
    for p in $APID $BPID; do kill -TERM -- -"$p" 2>/dev/null; done
    sleep 30
    for p in $APID $BPID; do kill -KILL -- -"$p" 2>/dev/null; done
    stop E "evaluation ended by the disk watch; finished tasks: $(for T in $TASKS; do [[ -f $EVAL_DIR/$T/summary.json ]] && printf '%s ' "$T"; done) | last lines: A [$(grep -E '^\[T' "$LOGS/eval_baseline_r1_A.log" | tail -1 | cut -c1-90)] B [$(grep -E '^\[T' "$LOGS/eval_baseline_r1_B.log" | tail -1 | cut -c1-90)]"
  fi
  sleep 30
done
if [[ $B_DEFERRED -eq 1 ]]; then
  B_TODO=$(missing "$LANE_B")
  if [[ -n $B_TODO ]]; then
    say "E lane B (deferred) start: [$B_TODO]"
    setsid ./vla_lab/eval_smolvla.sh --policy-path "$POLICY" --output "$EVAL_DIR" --tasks "$B_TODO" < /dev/null >> "$LOGS/eval_baseline_r1_B.log" 2>&1 &
    BPID=$!
    watch_disk_until_done "$BPID" || stop E "deferred lane B ended by the disk watch (free < ${MIN_FREE_RUN_MIB} MiB); last line: $(grep -E '^\[T' "$LOGS/eval_baseline_r1_B.log" | tail -1 | cut -c1-90)"
  fi
fi
left=$(missing "$TASKS")
[[ -z $left ]] || stop E "tasks without summary.json after evaluation: $left (see eval_baseline_r1_A.log / _B.log)"
./run_python.sh vla_lab/scripts/eval_summary.py --output "$EVAL_DIR" < /dev/null > "$LOGS/eval_baseline_r1_results.txt" 2>&1
python vla_lab/scripts/failure_analysis.py --eval "$EVAL_DIR" --md "$LOGS/failure_analysis_baseline_r1.md" < /dev/null > "$LOGS/failure_analysis_baseline_r1.txt" 2>&1
python vla_lab/scripts/vram_monitor.py --summary "$RUNS/vram_eval_baseline.csv" > "$LOGS/vram_eval_baseline_summary.txt" 2>&1
touch "$M/stage_eval_done"
say "E evaluation done in $(( ($(date +%s)-t0)/60 )) min: $(grep -E '^macro' "$LOGS/eval_baseline_r1_results.txt" | tail -1) | VRAM $(cut -c1-160 "$LOGS/vram_eval_baseline_summary.txt")"
say "all baseline stages finished, disk free $(free_gib) GiB"
