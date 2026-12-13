#!/usr/bin/env bash
# 800-demonstration candidate (coordinator 2026-12-10 01:36, plan 52-2; PREPARED ONLY - start it when the coordinator decides, at the
# F4 stage-1 verdict): 50 more demonstrations each for T1 and T7, on top of the 700 set (T2, T3, T9, T10 already at 100).
#   T7: the combo model's setting (grasp 5.5 cm, joint reset after the drawer, pull 0.200), seeds from 200.
#   T1: the baseline oracle by default, seeds from 200. For the H8 place target instead (if F7's T1 result favours it):
#       T1_NAME=T1h8_extra50 T1_ENVS="ORACLE_T1_PLACE_DX=0.036 ORACLE_T1_PLACE_DY=-0.006"
# Seeds 0..112 are used by the existing sets; 200.. is unused and inside the allowed 0..9999.
# One set at a time: hold new evaluations (NO_NEXT_EVAL) -> wait for the running evaluation(s) to end (none is interrupted) ->
# collect 50 -> release the hold -> export + validation (CPU). Before the next set it waits, with the hold released, until the disk
# has room for that set's raw frames (T1 about 13 GB, T7 about 31 GB) plus MIN_FREE_GIB; nothing is deleted here.
# After both: merged set RBY1-T1-T10-demo800 (800 episodes) and its Jacobian table logs/f1/fk_table_demo800.npz, marker d800_ready.
#   setsid nohup bash ~/vla_lab_runs/scripts/d800_collect.sh > ~/vla_lab_runs/logs/d800_collect.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/d800; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
SEED0=${SEED0:-200}; MIN_FREE_GIB=${MIN_FREE_GIB:-15}
T1_NAME=${T1_NAME:-T1_extra50}; T1_ENVS=${T1_ENVS:-}
T7_NAME=T7g55_extra50; T7_ENVS="ORACLE_T7_GRASP_DY=0.055 ORACLE_T7_GRASP_DZ=0 ORACLE_T7_POST_DRAWER_RESET=1 ORACLE_T7_PULL=0.200"
SETS=("$T1_NAME|T1|14|$T1_ENVS" "$T7_NAME|T7|32|$T7_ENVS")     # name | task | raw GiB | oracle switches
mkdir -p "$L"
say() { echo "$(date '+%F %T') [d800] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/d800_stopped"; exit 1; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
saved() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "$1/oracle_summary.json" 2>/dev/null || echo 0; }
sims() { pgrep -f '^[^ ]*python[^ ]* [^ ]*(eval_smolvla\.py --task|collect_oracle\.py|grasp_probe2\.py)' > /dev/null; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
(( SEED0 > 112 && SEED0 + 200 < 10000 )) || stop "seed start $SEED0 overlaps the existing sets (0..112) or leaves 0..9999"
[[ -e $EXP/merged/RBY1-T1-T10-demo800 ]] && stop "merged set demo800 exists: not touching it"
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD), disk free $(disk_gib) GiB; sets: ${SETS[*]}"
for spec in "${SETS[@]}"; do
  IFS='|' read -r name task raw envs <<< "$spec"
  out=$EXP/$name/oracle
  if [[ -f $M/collect_${name}_done ]]; then say "$name: already collected and validated"; continue; fi
  n=0; until (( $(disk_gib) >= raw + MIN_FREE_GIB )); do
    (( n++ % 30 == 0 )) && say "$name waits for disk: $(disk_gib) GiB free, needs $((raw + MIN_FREE_GIB)) (raw frames about $raw GB)"; sleep 60
  done
  [[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
  n=0; while sims; do (( n++ % 30 == 0 )) && say "$name waits for the running simulator(s) to end (new evaluations are held)"; sleep 20; done
  tries=0
  until (( $(saved "${out}_raw") >= 50 )); do
    (( tries++ >= 4 )) && stop "$name: collector did not reach 50 saved demonstrations after 4 runs"
    while (( $(avail_mib) < 10000 )); do sleep 30; done
    (( $(disk_gib) >= MIN_FREE_GIB )) || stop "disk free $(disk_gib) GiB during the collection of $name"
    say "$name: collector run $tries (task $task, seed start $SEED0, switches: ${envs:-none})"
    env $envs choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$task" --num-demos 50 --seed-start "$SEED0" --output "$out" < /dev/null >> "$L/${name}_collect.log" 2>&1
  done
  say "$name collection: $(python - "${out}_raw" <<'PY'
import json, sys
from pathlib import Path
att = [json.loads(l) for l in (Path(sys.argv[1]) / "oracle_attempts.jsonl").read_text().splitlines()]
ok = sorted(a["seed"] for a in att if a.get("saved")); bad = sorted((a["seed"], a.get("failure_stage")) for a in att if not a.get("saved"))
print(f"attempts {len(att)} saved {len(ok)} | saved seeds {ok[0]}..{ok[-1]} | failed seeds {bad} | self-contact attempts {sum(bool(a.get('self_contacts')) for a in att)}")
PY
) | disk free $(disk_gib) GiB"
  release; say "$name: evaluation hold released; export starts"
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
done
MERGED=$EXP/merged/RBY1-T1-T10-demo800
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$EXP/$T1_NAME/oracle" "$BASE/T2/oracle" "$EXP/T2_extra50/oracle" "$BASE/T3/oracle" "$EXP/T3_extra50/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" \
             "$EXP/T7_grasp55/oracle" "$EXP/$T7_NAME/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$EXP/T9_extra50/oracle" "$BASE/T10/oracle" "$EXP/T10_measure50/oracle" \
    --output "$MERGED" < /dev/null > "$L/merge.log" 2>&1
line=$(grep -E "^MERGED .* 800 episodes, .* 10 tasks" "$L/merge.log" | tail -1)
[[ -n $line ]] || stop "merge without a 'MERGED ... 800 episodes ... 10 tasks' line (see $L/merge.log)"
python "$S/fk_table.py" "$MERGED" "$LOGS/f1/fk_table_demo800.npz" > "$L/fk_table.out" 2>&1 || stop "Jacobian table for demo800 failed"
say "$line | Jacobian table ready | disk free $(disk_gib) GiB"; touch "$M/d800_ready"
