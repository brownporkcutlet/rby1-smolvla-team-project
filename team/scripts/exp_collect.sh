#!/usr/bin/env bash
# Collect + convert + validate one experiment set of oracle demonstrations. One simulator of mine at a time; the
# collector is started only with enough free memory and is stopped and resumed if memory runs out (the running
# evaluations and the training have priority). Nothing is deleted. Usage:
#   setsid nohup bash exp_collect.sh NAME TASK SEED_START NUM [ENV=VALUE ...] > logs/<NAME>_collect.out 2>&1 < /dev/null &
#   e.g. exp_collect.sh T3_extra50 T3 55 50          exp_collect.sh T10_graspY T10 0 50 ORACLE_T10_GRASP_AXIS=y
# Output: ~/datasets/vla_lab_exp/NAME/oracle (+ oracle_raw). Markers: markers/collect_<NAME>_{done,stopped}.
set -u
NAME=$1; TASK=$2; SEED0=$3; NUM=$4; shift 4
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
for kv in "$@"; do export "$kv"; done
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; EXP=~/datasets/vla_lab_exp
OUTD=$EXP/$NAME/oracle
NEED_GIB=${NEED_GIB:-10}; MIN_DISK_GIB=${MIN_DISK_GIB:-35}; RAW_GIB=${RAW_GIB:-20}
say() { echo "$(date '+%F %T') [$NAME] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/collect_${NAME}_stopped"; exit 1; }
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
mine_running() { pgrep -f 'collect_oracl[e].py|grasp_prob[e].py' > /dev/null; }
cd ~/lightwheel_rby1_transfer
[[ $(git rev-parse --abbrev-ref HEAD) == team-exp ]] || stop "repository is not on branch team-exp"
[[ -z $(git status --porcelain vla_lab/scripts/oracle.py) ]] || stop "oracle.py has uncommitted changes"
(( SEED0 >= 0 && SEED0 + 3 * NUM < 10000 )) || stop "seed range leaves 0..9999"
say "start (pid $$): task $TASK, $NUM demonstrations from seed $SEED0, switches: ${*:-none}; oracle.py at $(git rev-parse --short HEAD); disk free $(disk_gib) GiB"
(( $(disk_gib) - RAW_GIB >= MIN_DISK_GIB )) || stop "disk: $(disk_gib) GiB free, about $RAW_GIB GiB of raw frames would leave less than $MIN_DISK_GIB GiB"
tries=0
while :; do
  n=0
  while (( $(avail_mib) < NEED_GIB * 1024 )) || mine_running; do
    (( n++ % 10 == 0 )) && say "collection waits: MemAvailable $(( $(avail_mib) / 1024 )) GiB (needs $NEED_GIB) or another collector/probe of mine is running"
    sleep 60
  done
  say "collector start (attempt run $((++tries)), MemAvailable $(( $(avail_mib) / 1024 )) GiB)"
  # oom_score_adj 1000: if memory runs out the kernel takes my collector, never an evaluation or the training
  setsid choom -n 1000 -- ./vla_lab/collect_oracle.sh --task "$TASK" --num-demos "$NUM" --seed-start "$SEED0" --output "$OUTD" < /dev/null >> "$LOGS/${NAME}_collect.log" 2>&1 &
  cpid=$!; low=0; killed=0
  while kill -0 $cpid 2>/dev/null; do
    sleep 10
    if (( $(avail_mib) < 1500 )); then low=$((low+1)); else low=0; fi
    if (( low >= 2 )); then
      say "memory low (MemAvailable $(avail_mib) MiB twice): stopping my collector, it resumes when memory is back"
      pkill -TERM -f "collect_oracl[e].py --task $TASK" ; killed=1; sleep 15; pkill -KILL -f "collect_oracl[e].py --task $TASK" 2>/dev/null
      break
    fi
    (( $(disk_gib) < MIN_DISK_GIB )) && { pkill -TERM -f "collect_oracl[e].py --task $TASK"; stop "disk free fell below $MIN_DISK_GIB GiB during collection"; }
  done
  wait $cpid 2>/dev/null; rc=$?
  [[ -f ${OUTD}_raw/oracle_summary.json ]] && saved=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['saved'])" "${OUTD}_raw/oracle_summary.json") || saved=0
  (( saved >= NUM )) && break
  if (( killed == 0 && rc == 137 )); then killed=1; say "collector was killed (exit 137, most likely by the kernel for memory); it resumes"; fi
  (( killed == 0 )) && stop "collector ended with $saved/$NUM saved (see ${NAME}_collect.log): $(tail -3 "$LOGS/${NAME}_collect.log" | tr '\n' ' ' | cut -c1-300)"
  (( tries >= 6 )) && stop "collector was stopped for memory $tries times"
done
summ=$(python - "${OUTD}_raw" <<'PY' 2>&1
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); d = json.loads((root / "oracle_summary.json").read_text())
att = [json.loads(l) for l in (root / "oracle_attempts.jsonl").read_text().splitlines()]
ok = sorted(a["seed"] for a in att if a.get("saved")); bad = sorted((a["seed"], a.get("failure_stage")) for a in att if not a.get("saved"))
dup = len(ok) - len(set(ok))
print(f"attempts {d['attempts']} saved {d['saved']} | saved seeds {ok[0]}..{ok[-1]} (duplicates {dup}) | failed seeds {bad} | self-contact attempts {sum(bool(a.get('self_contacts')) for a in att)}")
(root / "saved_seeds.json").write_text(json.dumps({"saved": ok, "failed": bad}))
PY
)
say "collection: $summ"
./export_dataset.sh --output "$OUTD" --format rby1 --validate < /dev/null >> "$LOGS/${NAME}_export.log" 2>&1
val=$(python - "$EXP/$NAME/validation.json" "$NUM" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("episodes") == int(sys.argv[2]) and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True
print(("VALID" if ok else "INVALID"), json.dumps({k: d.get(k) for k in ("episodes", "frames", "numeric_arrays_exact_to_raw", "all_video_frame_counts_match")}))
PY
)
say "export: $val | disk free $(disk_gib) GiB"
[[ $val == VALID* ]] || stop "converted dataset did not validate"
touch "$M/collect_${NAME}_done"
