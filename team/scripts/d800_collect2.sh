#!/usr/bin/env bash
# 800-demonstration set (coordinator 2026-12-10 09:31, plan 52-3; replaces the prepared d800_collect.sh, which was never started):
# 50 more demonstrations each for T1 and T7 on top of the 700 set (T2, T3, T9, T10 already at 100) -> 800, every task <= 100.
#   T1: the baseline oracle, seeds from 200.      T7: the combo model's setting (grasp 5.5 cm, joint reset after the drawer, pull 0.200), seeds from 200.
# Seeds 0..112 are used by the existing sets; 200.. is unused and inside the allowed 0..9999.
# GPU plan: the collector (about 3.2 GB) takes one simulator slot.
#   - a training is running: collector alone (training 8.5 + collector 3.2 + evaluation 5.1 would not fit) -> new evaluations held;
#   - no training: collector + ONE evaluation (MAX_EVAL_LANES is kept at 1 from start to end of this script, so that neither the
#     second set nor the F9 training has to wait hours for a second running evaluation).
# No running evaluation is ever interrupted. The hold (NO_NEXT_EVAL) is taken before each collector start and released as soon as
# the collector is on the GPU and no training is running (or when the collection ends).
# Per set: collect 50 -> export + validation -> remove the validated raw camera frames (the scope the owner approved on
# 2026-12-08 21:05 KST: validated + converted raw PNG frames only; non-image records are copied to oracle_raw_meta and compared first;
# literal absolute paths; logged to logs/raw_deleted.log). T7's raw frames (about 30 GB) need the room T1's raw frames free.
# Stops (marker d800_stopped) if the disk would go below MIN_FREE_GIB (10).
# After both: merged set RBY1-T1-T10-demo800 (800 episodes), Jacobian table logs/f1/fk_table_demo800.npz, marker d800_ready.
#   setsid nohup bash ~/vla_lab_runs/scripts/d800_collect2.sh > ~/vla_lab_runs/logs/d800_collect2.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/d800; M=$LOGS/markers; S=$RUNS/scripts; EXP=$HOME/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
SEED0=${SEED0:-200}; MIN_FREE_GIB=${MIN_FREE_GIB:-10}
T1_NAME=T1_extra50; T7_NAME=T7g55_extra50
SETS=("$T1_NAME|T1|14|" "$T7_NAME|T7|32|ORACLE_T7_GRASP_DY=0.055 ORACLE_T7_GRASP_DZ=0 ORACLE_T7_POST_DRAWER_RESET=1 ORACLE_T7_PULL=0.200")   # name | task | raw GiB | oracle switches
mkdir -p "$L"
say() { echo "$(date '+%F %T') [d800] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0; KEEP=""
hold() { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
cleanup() { release; [[ -n $KEEP ]] && kill "$KEEP" 2>/dev/null; [[ -f $M/d800_handover ]] || echo 2 > "$RUNS/MAX_EVAL_LANES"; }
trap cleanup EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/d800_stopped"; exit 1; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
saved() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "$1/oracle_summary.json" 2>/dev/null || echo 0; }
n_eval() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }
n_coll() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*(collect_oracle\.py|grasp_probe2\.py)' || true; }
training() { [[ -f $M/train_pending ]] || pgrep -f '^[^ ]*python[^ ]* .*(train_smolvla|train_screen)\.py' > /dev/null; }
room() { (( $(n_coll) == 0 )) || return 1; if training; then (( $(n_eval) == 0 )); else (( $(n_eval) <= 1 )); fi; }   # GPU room for one collector
coll_gpu() {   # MiB the collector holds on the GPU (0 when it is not there yet)
  local p; p=$(pgrep -f '^[^ ]*python[^ ]* [^ ]*collect_oracle\.py' | head -1); [[ -n $p ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$p" '$1==p {v=$2} END {print v+0}'
}
render_ok() { [[ $(cat "$M/render_ok_$1" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" ]]; }
info() { python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['total_episodes'], d['total_frames'])" "$1/meta/info.json" 2>/dev/null || echo "unreadable"; }

remove_raw() {   # name: removes the raw camera frames of a validated, converted set after the same checks as exp_raw_prepare.sh
  local name=$1 raw ds=$EXP/$1/oracle keep=$EXP/$1/oracle_raw_meta why="" nv badv=0 v nk nf=0 npng nother frames f size
  case $name in
    T1_extra50)    raw=$HOME/datasets/vla_lab_exp/T1_extra50/oracle_raw ;;
    T7g55_extra50) raw=$HOME/datasets/vla_lab_exp/T7g55_extra50/oracle_raw ;;
    *) say "$name: no raw-frame removal defined"; return 1 ;;
  esac
  [[ -f $M/collect_${name}_done ]] || why="$why no-done-marker"
  [[ -d $raw && ! -L $raw && $(realpath "$raw") == "$raw" ]] || why="$why raw-path"
  [[ $(info "$ds") == 50\ * ]] || why="$why dataset=$(info "$ds")"
  [[ -n $(find "$ds/data" -name '*.parquet' -print -quit 2>/dev/null) ]] || why="$why no-parquet"
  nv=$(find "$ds/videos" -name '*.mp4' 2>/dev/null | wc -l); (( nv == 150 )) || why="$why videos=$nv"
  frames=$(python - "$EXP/$name/validation.json" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(d.get("frames") if ok else -1)
PY
)
  [[ $frames =~ ^[0-9]+$ ]] || why="$why validation"
  for v in $(find "$ds/videos" -name '*.mp4'); do ffprobe -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$v" > /dev/null 2>&1 || badv=$((badv+1)); done
  (( badv == 0 )) || why="$why unreadable-videos=$badv"
  ionice -c3 nice -n 15 rsync -a --exclude='first_person/' --exclude='left_hand/' --exclude='right_hand/' "$raw/" "$keep/" || why="$why keep-copy"
  nk=$(find "$keep" -mindepth 2 -maxdepth 2 -name success_state.jsonl | wc -l); (( nk >= 50 )) || why="$why keep-episodes=$nk"
  while IFS= read -r -d '' f; do nf=$((nf+1)); cmp -s "$f" "$keep/${f#"$raw"/}" || { why="$why keep-differs:${f#"$raw"/}"; break; }; done \
     < <(find "$raw" -type f -not -path '*/first_person/*' -not -path '*/left_hand/*' -not -path '*/right_hand/*' -print0)
  npng=$(find "$raw" -type f -name '*.png' | wc -l)
  nother=$(find "$raw" -type f \( -path '*/first_person/*' -o -path '*/left_hand/*' -o -path '*/right_hand/*' \) -not -name '*.png' | wc -l)
  (( nother == 0 )) || why="$why non-png-in-camera-folders=$nother"
  [[ $frames =~ ^[0-9]+$ ]] && (( npng < 3 * frames )) && why="$why png=$npng<3x$frames"
  if [[ -n $why ]]; then say "$name: raw frames NOT removed:$why"; return 1; fi
  size=$(du -sh "$raw" | cut -f1)
  case $name in
    T1_extra50)    rm -rf $HOME/datasets/vla_lab_exp/T1_extra50/oracle_raw ;;
    T7g55_extra50) rm -rf $HOME/datasets/vla_lab_exp/T7g55_extra50/oracle_raw ;;
  esac
  echo "$(date '+%F %T') removed $raw (was $size, $npng PNG frames; converted set has $frames frames x 3 cameras); kept non-image files in oracle_raw_meta ($(du -sh "$keep" | cut -f1), $nf files, checksums equal); converted dataset (50 episodes, validation exact to raw, 150 videos readable) untouched; by d800_collect2.sh under the owner's message 2026-12-08 21:05 KST (\"ㅇㅇ 알아서 지우고 계속해\") and the scope stated then (validated + converted raw frames only); disk free now $(disk_gib) GiB" >> "$LOGS/raw_deleted.log"
  say "$name: validated raw frames removed ($size); disk free $(disk_gib) GiB"
}

cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
(( SEED0 > 112 && SEED0 + 200 < 10000 )) || stop "seed start $SEED0 overlaps the existing sets (0..112) or leaves 0..9999"
[[ -e $EXP/merged/RBY1-T1-T10-demo800 ]] && stop "merged set demo800 exists: not touching it"
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
( while kill -0 $$ 2>/dev/null; do echo 1 > "$RUNS/MAX_EVAL_LANES"; sleep 10; done ) & KEEP=$!
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD), disk free $(disk_gib) GiB, one evaluation lane while this runs; sets: ${SETS[*]}"
for spec in "${SETS[@]}"; do
  IFS='|' read -r name task raw envs <<< "$spec"
  out=$EXP/$name/oracle
  if [[ -f $M/collect_${name}_done ]]; then say "$name: already collected and validated"
  else
    render_ok "$task" || stop "$name: cameras of $task are not verified in this boot (render_ok_$task)"
    n=0; until (( $(disk_gib) >= raw + MIN_FREE_GIB )); do
      (( n++ % 30 == 0 )) && say "$name waits for disk: $(disk_gib) GiB free, needs $((raw + MIN_FREE_GIB)) (raw frames about $raw GB)"; sleep 60
    done
    tries=0
    until (( $(saved "${out}_raw") >= 50 )); do
      (( tries++ >= 4 )) && stop "$name: collector did not reach 50 saved demonstrations after 4 runs"
      hold
      n=0; until room; do (( n++ % 30 == 0 )) && say "$name waits for a simulator slot (evaluations $(n_eval), collectors $(n_coll), training $(training && echo yes || echo no)); new evaluations are held"; sleep 20; done
      while (( $(avail_mib) < 10000 )); do sleep 30; done
      (( $(disk_gib) >= MIN_FREE_GIB )) || stop "disk free $(disk_gib) GiB before the collection of $name"
      say "$name: collector run $tries (task $task, seed start $SEED0, switches: ${envs:-none}; evaluations running $(n_eval), training $(training && echo yes || echo no))"
      # shellcheck disable=SC2086
      env $envs choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$task" --num-demos 50 --seed-start "$SEED0" --output "$out" < /dev/null >> "$L/${name}_collect.log" 2>&1 &
      CP=$!
      while kill -0 "$CP" 2>/dev/null; do
        if (( HELD )) && ! training && (( $(coll_gpu) >= 2500 )); then release; say "$name: collector is on the GPU ($(coll_gpu) MiB) and no training runs: hold released, one evaluation may run beside it"; fi
        if (( $(disk_gib) < MIN_FREE_GIB )); then pkill -f '^[^ ]*python[^ ]* [^ ]*collect_oracle\.py'; stop "disk free $(disk_gib) GiB (< $MIN_FREE_GIB) during the collection of $name: collector stopped, saved demonstrations kept"; fi
        sleep 15
      done
      wait "$CP"
    done
    say "$name collection: $(python - "${out}_raw" <<'PY'
import json, sys
from pathlib import Path
att = [json.loads(l) for l in (Path(sys.argv[1]) / "oracle_attempts.jsonl").read_text().splitlines()]
ok = sorted(a["seed"] for a in att if a.get("saved")); bad = sorted((a["seed"], a.get("failure_stage")) for a in att if not a.get("saved"))
print(f"attempts {len(att)} saved {len(ok)} | saved seeds {ok[0]}..{ok[-1]} | failed seeds {bad} | self-contact attempts {sum(bool(a.get('self_contacts')) for a in att)}")
PY
) | disk free $(disk_gib) GiB"
    release; say "$name: export starts"
    ./export_dataset.sh --output "$out" --format rby1 --validate < /dev/null >> "$L/${name}_export.log" 2>&1
    val=$(python - "$EXP/$name/validation.json" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match")}))
PY
)
    say "$name export: $val"
    [[ $val == VALID* ]] || stop "$name: converted dataset did not validate"
    touch "$M/collect_${name}_done"
  fi
  [[ -d $EXP/$name/oracle_raw ]] && { remove_raw "$name" || say "$name: raw frames stay (see the line above); the next step waits for disk room"; }
done
(( $(disk_gib) >= MIN_FREE_GIB + 7 )) || stop "disk free $(disk_gib) GiB before the merge (needs about 6 GB + $MIN_FREE_GIB)"
MERGED=$EXP/merged/RBY1-T1-T10-demo800
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$EXP/$T1_NAME/oracle" "$BASE/T2/oracle" "$EXP/T2_extra50/oracle" "$BASE/T3/oracle" "$EXP/T3_extra50/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" \
             "$EXP/T7_grasp55/oracle" "$EXP/$T7_NAME/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$EXP/T9_extra50/oracle" "$BASE/T10/oracle" "$EXP/T10_measure50/oracle" \
    --output "$MERGED" < /dev/null > "$L/merge.log" 2>&1
line=$(grep -E "^MERGED .* 800 episodes, .* 10 tasks" "$L/merge.log" | tail -1)
[[ -n $line ]] || stop "merge without a 'MERGED ... 800 episodes ... 10 tasks' line (see $L/merge.log)"
python "$S/fk_table.py" "$MERGED" "$LOGS/f1/fk_table_demo800.npz" > "$L/fk_table.out" 2>&1 || stop "Jacobian table for demo800 failed"
# hand the single lane over to the F9 training (its full_train.sh sets and releases markers/train_pending itself), if its chain is waiting
if pgrep -f '^bash [^ ]*f9_chain\.sh' > /dev/null; then touch "$M/train_pending" "$M/d800_handover"; fi
say "$line | Jacobian table ready | disk free $(disk_gib) GiB"; touch "$M/d800_ready"
