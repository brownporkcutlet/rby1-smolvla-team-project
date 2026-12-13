#!/usr/bin/env bash
# H12: T9 demonstrations whose closing push is commanded deeper (ORACLE_T9_PUSH_EXTRA; rule in logs/predictions_resume_1207.md, "6").
# Runs after the F4 T9 evaluation that is in progress (never interrupts it), before F4 T10 and the second F3 round:
#   gate on seeds 0..9 (values 0.018, then 0.016, then 0.014: the first that passes; coordinator 19:24) -> if passed, the same folder is continued to 50 saved
#   demonstrations from seed 0 -> export + validation -> merged sets (a) combo with T9 replaced, (b) M3 with T9 replaced -> Jacobian tables.
# New evaluations are held (NO_NEXT_EVAL) from just before the F4 T9 evaluation ends until the collection is over; released here,
# also on failure. Exports and merges are CPU work and run with the hold released.
#   setsid nohup bash ~/vla_lab_runs/scripts/h12_collect2.sh > ~/vla_lab_runs/logs/h12_collect2.out 2>&1 < /dev/null &
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/h12; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
mkdir -p "$L"
say() { echo "$(date '+%F %T') [h12] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
stop() { say "STOPPED: $1"; echo "$1" > "$M/h12_stopped"; exit 1; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
saved() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "$1/oracle_summary.json" 2>/dev/null || echo 0; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
(( $(disk_gib) >= 45 )) || stop "disk free $(disk_gib) GiB: the raw set (about 24 GB) and two merged sets need more"
[[ -e $EXP/T9_h12 ]] && stop "$EXP/T9_h12 exists: not touching it"
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "start (pid $$), oracle.py at $(git rev-parse --short HEAD), disk free $(disk_gib) GiB; waits for the running F4 T9 evaluation"
nearly() { [[ -f $RUNS/eval_f4_r1/T9/summary.json ]] || (( $(ls "$RUNS"/eval_f4_r1/T9/episode_seed*.npz 2>/dev/null | wc -l) >= 49 )); }
until nearly; do sleep 30; done
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
until [[ -f $RUNS/eval_f4_r1/T9/summary.json ]]; do sleep 10; done
while pgrep -f '^[^ ]*python[^ ]* [^ ]*(eval_smolvla\.py --task|collect_oracle\.py|grasp_probe2\.py)' > /dev/null; do sleep 20; done
say "evaluation lane held for the H12 gate and collection"
collect() {   # value n max-attempts-or-empty
  while (( $(avail_mib) < 10000 )); do sleep 30; done
  env ORACLE_T9_PUSH_EXTRA="$1" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T9 --num-demos "$2" ${3:+--max-attempts "$3"} --seed-start 0 --output "$EXP/T9_h12/oracle" < /dev/null >> "$L/collect.log" 2>&1
}
VALUE=""
for V in 0.018 0.016 0.014; do
  say "gate: ORACLE_T9_PUSH_EXTRA=$V, seeds 0..9"
  collect "$V" 10 10
  python "$S/h12_gate.py" "$EXP/T9_h12" 10 > "$L/gate_$V.md" 2> "$L/gate_$V.err"; rc=$?
  say "gate $V: $(tail -1 "$L/gate_$V.md") | $(grep -E '^명령' "$L/gate_$V.md" | tail -1)"
  if (( rc == 0 )); then VALUE=$V; break; fi
  mkdir -p "$EXP/_check"; mv "$EXP/T9_h12" "$EXP/_check/T9_h12_gate_$V"     # kept aside (nothing is deleted), the next value starts in a fresh folder
done
if [[ -z $VALUE ]]; then echo "all three values failed" > "$M/h12_gate_failed"; release; say "GATE FAILED for 0.018, 0.016 and 0.014: H12 stops at the oracle; evaluation hold released"; exit 0; fi
echo "$VALUE" > "$M/h12_gate_pass"; echo "$VALUE" > "$L/value.txt"
say "gate PASSED with $VALUE: the collection continues to 50 demonstrations in the same folder"
tries=0
until (( $(saved "$EXP/T9_h12/oracle_raw") >= 50 )); do
  (( tries++ >= 4 )) && stop "collector did not reach 50 saved demonstrations after 4 runs"
  (( $(disk_gib) >= 22 )) || stop "disk free $(disk_gib) GiB during the collection"
  collect "$VALUE" 50 ""
done
say "collection: $(python - "$EXP/T9_h12/oracle_raw" <<'PY'
import json, sys
from pathlib import Path
att = [json.loads(l) for l in (Path(sys.argv[1]) / "oracle_attempts.jsonl").read_text().splitlines()]
ok = sorted(a["seed"] for a in att if a.get("saved")); bad = sorted((a["seed"], a.get("failure_stage")) for a in att if not a.get("saved"))
dr = [1000 * max(v for d in a["final_state"]["joints"].values() for v in d.values()) for a in att if a.get("saved")]
print(f"attempts {len(att)} saved {len(ok)} | saved seeds {ok[0]}..{ok[-1]} | failed seeds {bad} | self-contact attempts {sum(bool(a.get('self_contacts')) for a in att)} | drawer end max {max(dr):.2f} mm")
PY
) | disk free $(disk_gib) GiB"
release; say "collection done; evaluation hold released; export starts"
./export_dataset.sh --output "$EXP/T9_h12/oracle" --format rby1 --validate < /dev/null >> "$L/export.log" 2>&1
val=$(python - "$EXP/T9_h12/validation.json" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match")}))
PY
)
say "export: $val"
[[ $val == VALID* ]] || stop "converted dataset did not validate"
touch "$M/collect_T9_h12_done"
merge() {   # name marker inputs...
  local name=$1 mark=$2; shift 2; local out=$EXP/merged/$name
  [[ -e $out ]] && stop "$out exists: not touching it"
  ./run_python.sh vla_lab/scripts/merge_datasets.py --inputs "$@" --output "$out" < /dev/null > "$L/merge_$mark.log" 2>&1
  local line; line=$(grep -E "^MERGED .* 500 episodes, .* 10 tasks" "$L/merge_$mark.log" | tail -1)
  [[ -n $line ]] || stop "merge $name without a 'MERGED ... 500 episodes ... 10 tasks' line"
  python "$S/fk_table.py" "$out" "$LOGS/f1/fk_table_h12$mark.npz" > "$L/fk_table_$mark.out" 2>&1 || stop "Jacobian table for $name failed"
  say "$line | Jacobian table ready"; touch "$M/h12_${mark}_ready"
}
merge RBY1-T1-T10-h12a a "$BASE/T1/oracle" "$BASE/T2/oracle" "$BASE/T3/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$EXP/T9_h12/oracle" "$BASE/T10/oracle"
merge RBY1-T1-T10-h12b b "$EXP/T1_h8/oracle" "$EXP/T2_depth6/oracle" "$BASE/T3/oracle" "$EXP/T4_pull20/oracle" "$EXP/T5_finger/oracle" "$BASE/T6/oracle" "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$EXP/T9_h12/oracle" "$BASE/T10/oracle"
say "both merged sets ready (disk free $(disk_gib) GiB)"
