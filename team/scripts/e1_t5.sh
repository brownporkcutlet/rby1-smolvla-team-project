#!/usr/bin/env bash
# Oracle tests for the T5 "finger" push mode (H10b), in the evaluation lane once combo r3 T9 has finished. All runs are
# --dry-run (no raw frames saved): success, door angle at the end, contacts and move errors come from oracle_attempts.jsonl.
# New evaluations are held while this runs; the hold is released by this script itself (also when it fails).
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/e1_t5; M=$LOGS/markers; S=$RUNS/scripts; C=~/datasets/vla_lab_exp/_check/t5b
mkdir -p "$L" "$C"
say() { echo "$(date '+%F %T') [e1-t5] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
f2_near_end() { (( $(grep -c 'step:' "$LOGS/train_f2vlm.log" 2>/dev/null) >= 238 )) && [[ ! -f $M/train_f2vlm_done ]]; }
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
say "waits for combo r3 T9 to finish (pid $$), oracle.py at $(git rev-parse --short HEAD)"
until (( $(ls "$RUNS"/eval_combo_r3/T9/episode_seed*.npz 2>/dev/null | wc -l) >= 49 )); do sleep 30; done
touch "$RUNS/NO_NEXT_EVAL"; HELD=1
while pgrep -f 'eval_smolvl[a].py --task' > /dev/null; do sleep 10; done
say "start: evaluation lane held for the T5 oracle tests"
run() {   # name seed [ENV=VAL ...]  -> one dry-run attempt; prints a result line
  local name=$1 seed=$2; shift 2
  f2_near_end && { say "skipped $name (the F2 training is about to end)"; return 1; }
  if [[ ! -f $C/$name/oracle_raw/oracle_attempts.jsonl ]]; then
    while (( $(avail_mib) < 9000 )); do sleep 20; done
    env "$@" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T5 --num-demos 1 --max-attempts 1 --seed-start "$seed" --dry-run --output "$C/$name/oracle" ${VIDEO:+--video-all "$C/$name/video" --video-camera grid} < /dev/null >> "$L/$name.log" 2>&1
  fi
  python - "$C/$name/oracle_raw/oracle_attempts.jsonl" "$name" <<'PY' | tee -a "$L/results.txt"
import json, sys
try:
    a = json.loads(open(sys.argv[1]).read().splitlines()[-1])
    q = [v for d in a["final_state"]["joints"].values() for k, v in d.items() if k == "microjoint"]
    mv = [(m[0], round(100 * m[1], 1)) for m in a["moves"] if m[1] > 0.02]
    print(f"RESULT {sys.argv[2]} seed {a['seed']}: {'SUCCESS' if a['saved'] else 'FAIL (' + str(a.get('failure_stage')) + ')'} | frames {a['frames']} | door at the end {q[0] if q else float('nan'):.2f} rad (needs 0.942) | moves over 2 cm off: {mv or 'none'} | self contact {sorted(a['self_contacts']) or 'none'} | scene contacts {[(k.split('|')[0] + '|' + k.split('/')[-1], v['frames']) for k, v in a['scene_contacts'].items()]}")
except Exception as e:
    print(f"RESULT {sys.argv[2]}: no record ({e})")
PY
}
ok() { grep -q "^RESULT $1 seed [0-9]*: SUCCESS" "$L/results.txt"; }
run post_default 0 M2=1
say "default (post) seed 0: $(grep '^RESULT post_default ' "$L/results.txt" | tail -1 | cut -c1-300)"
W=""
VIDEO=1 run finger_a 0 ORACLE_T5_PUSH_MODE=finger && ok finger_a && W="ORACLE_T5_PUSH_MODE=finger"
[[ -z $W ]] && VIDEO=1 run finger_b 0 ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.025 && ok finger_b && W="ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.025"
[[ -z $W ]] && VIDEO=1 run finger_c 0 ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.036 && ok finger_c && W="ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.036"
[[ -z $W ]] && VIDEO=1 run finger_d 0 ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_TARGET_DEG=60 && ok finger_d && W="ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_TARGET_DEG=60"
while read -r line; do say "${line:0:420}"; done < <(grep '^RESULT finger_' "$L/results.txt")
if [[ -z $W ]]; then say "no finger setting opened the door on seed 0: tests end here"; touch "$M/e1_t5_done"; exit 0; fi
say "working finger setting: $W -> seeds 1..4 and the tolerance probes (insertion point off along the door normal / in height), both modes"
for s in 1 2 3 4; do run "finger_s$s" "$s" $W; done
for d in -0.015 -0.010 -0.005 0.005 0.010 0.015; do
  run "probe_finger_doff$d" 0 $W ORACLE_T5_PROBE_DOFF=$d
  run "probe_post_doff$d" 0 ORACLE_T5_PROBE_DOFF=$d
done
for z in 0.02 0.04; do
  run "probe_finger_dz$z" 0 $W ORACLE_T5_PROBE_DZ=$z
  run "probe_post_dz$z" 0 ORACLE_T5_PROBE_DZ=$z
done
echo "$W" > "$L/working_setting.txt"
say "summary: finger seeds 0..4 success $(grep -cE '^RESULT finger_(a|b|c|d|s[1-4]) seed [0-9]: SUCCESS' "$L/results.txt") | probes held: finger $(grep -cE '^RESULT probe_finger_.*SUCCESS' "$L/results.txt")/8, post $(grep -cE '^RESULT probe_post_.*SUCCESS' "$L/results.txt")/8"
touch "$M/e1_t5_done"
