#!/usr/bin/env bash
# M3 demonstrations: T1 with the H8 place target, T2 with a 6 mm rim bite (H9b), T5 with the one-finger door push (H10b), 50 each
# from seed 0 like the baseline sets; then export + validation and the merged dataset (final model's set with T1, T2, T5 replaced).
# START ONLY AFTER THE OWNER HAS FREED DISK SPACE: needs about 45 GB (checked below). The three collectors run back to back under one
# evaluation hold (released here, also on failure); exports and the merge are CPU work and run with the hold released.
#   setsid nohup bash ~/vla_lab_runs/scripts/m3_collect.sh > ~/vla_lab_runs/logs/m3_collect.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
say() { echo "$(date '+%F %T') [m3] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/m3_collect_stopped"; exit 1; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
(( $(disk_gib) >= 68 )) || stop "disk free $(disk_gib) GiB: the three raw sets (about 43 GB), the merged set and the model need 48 GB and 20 GiB must stay free"
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD), disk free $(disk_gib) GiB"
SETS=("T2_depth6|T2|ORACLE_T2_GRASP_DEPTH=0.006" "T1_h8|T1|ORACLE_T1_PLACE_DX=0.036 ORACLE_T1_PLACE_DY=-0.006" "T5_finger|T5|ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.0255")
# simulator order: after F2's T4 and T7. The hold is set when the later of the two is on its last episode, so that the dispatcher
# does not start the next evaluation in between; the collectors then run as the only simulator (a training may be running).
nearly() { [[ -f $RUNS/eval_f2vlm_r1/$1/summary.json ]] || (( $(ls "$RUNS"/eval_f2vlm_r1/$1/episode_seed*.npz 2>/dev/null | wc -l) >= 49 )); }
say "waits for the F2 evaluations of T4 and T7"
until nearly T4 && nearly T7; do sleep 30; done
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
until [[ -f $RUNS/eval_f2vlm_r1/T4/summary.json && -f $RUNS/eval_f2vlm_r1/T7/summary.json ]]; do sleep 10; done
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
while pgrep -f '^[^ ]*python[^ ]* [^ ]*(eval_smolvla\.py --task|collect_oracle\.py|grasp_probe2\.py)' > /dev/null; do sleep 20; done
say "evaluation lane held for the three collections"
for spec in "${SETS[@]}"; do
  IFS='|' read -r name task envs <<< "$spec"
  out=$EXP/$name/oracle; tries=0
  until [[ -f ${out}_raw/oracle_summary.json ]] && (( $(python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "${out}_raw/oracle_summary.json") >= 50 )); do
    (( tries++ >= 4 )) && stop "$name: collector did not reach 50 saved demonstrations after 4 runs"
    while (( $(avail_mib) < 10000 )); do sleep 30; done
    (( $(disk_gib) >= 24 )) || stop "disk free $(disk_gib) GiB during the collection of $name"
    say "$name: collector run $tries (task $task, seed 0, switches: $envs)"
    env $envs choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$task" --num-demos 50 --seed-start 0 --output "$out" < /dev/null >> "$LOGS/${name}_collect.log" 2>&1
  done
  say "$name collection: $(python - "${out}_raw" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); att = [json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines()]
ok = sorted(a["seed"] for a in att if a.get("saved")); bad = sorted((a["seed"], a.get("failure_stage")) for a in att if not a.get("saved"))
print(f"attempts {len(att)} saved {len(ok)} | saved seeds {ok[0]}..{ok[-1]} | failed seeds {bad} | self-contact attempts {sum(bool(a.get('self_contacts')) for a in att)}")
PY
) | disk free $(disk_gib) GiB"
done
release; say "collections done; evaluation hold released; exports start"
for spec in "${SETS[@]}"; do
  IFS='|' read -r name task envs <<< "$spec"
  ./export_dataset.sh --output "$EXP/$name/oracle" --format rby1 --validate < /dev/null >> "$LOGS/${name}_export.log" 2>&1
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
MERGED=$EXP/merged/RBY1-T1-T10-m3
[[ -e $MERGED ]] && stop "$MERGED exists: not touching it"
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$EXP/T1_h8/oracle" "$EXP/T2_depth6/oracle" "$BASE/T3/oracle" "$EXP/T4_pull20/oracle" "$EXP/T5_finger/oracle" "$BASE/T6/oracle" "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$BASE/T10/oracle" \
    --output "$MERGED" < /dev/null > "$LOGS/m3_merge.log" 2>&1
line=$(grep -E "^MERGED .* 500 episodes, .* 10 tasks" "$LOGS/m3_merge.log" | tail -1)
[[ -n $line ]] || stop "merge without a 'MERGED ... 500 episodes ... 10 tasks' line (see m3_merge.log)"
echo "T1 T2 T5" > "$LOGS/m3_stage1_tasks.txt"
say "T5 demonstrations: $(python3 - "$EXP/T5_finger/oracle_raw/oracle_attempts.jsonl" <<'PY'
import json, sys
A = [json.loads(l) for l in open(sys.argv[1])]; S = [a for a in A if a.get("saved")]
ins = [100 * m[1] for a in S for m in a["moves"] if m[0] == "push_insert"]
door = [v for a in S for d in a["final_state"]["joints"].values() for k, v in d.items() if k == "microjoint"]
print(f"{len(S)} saved; insertion move error max {max(ins):.2f} cm, median {sorted(ins)[len(ins)//2]:.2f} cm (clean insertion: under 1 cm; on top of the door: about 4.4 cm), demonstrations over 1 cm: {sum(x > 1.0 for x in ins)}; door at the end min {min(door):.2f} rad (needs 0.942)")
PY
)"
say "$line | disk free $(disk_gib) GiB"; touch "$M/m3_merge_done"
