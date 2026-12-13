#!/usr/bin/env bash
# T5 finger mode with the insertion point moved 0.5 cm toward the microwave body (ORACLE_T5_FINGER_INS=-0.0255): seeds 0..4 and
# the same offsets along the door normal as before. Dry runs (no frames saved). Takes the evaluation lane right after the
# tolerance maps (about 20 min); the hold is released here, also on failure.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/e1_t5; M=$LOGS/markers; C=~/datasets/vla_lab_exp/_check/t5b
say() { echo "$(date '+%F %T') [e3-t5] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
avail_mib() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
cd ~/lightwheel_rby1_transfer
for v in $(env | grep -o '^ORACLE_[A-Z0-9_]*'); do unset "$v"; done
until [[ -f $M/e2_maps_done ]]; do sleep 2; done
sleep 4
touch "$RUNS/NO_NEXT_EVAL"; HELD=1
while pgrep -f 'eval_smolvl[a].py --task|collect_oracl[e].py|grasp_probe[2].py' > /dev/null; do sleep 15; done
W="ORACLE_T5_PUSH_MODE=finger ORACLE_T5_FINGER_INS=-0.0255"
run() {   # name seed [ENV=VAL ...]
  local name=$1 seed=$2; shift 2
  if [[ ! -f $C/$name/oracle_raw/oracle_attempts.jsonl ]]; then
    while (( $(avail_mib) < 9000 )); do sleep 20; done
    env "$@" choom -n 1000 -- ./vla_lab/collect_oracle.sh --task T5 --num-demos 1 --max-attempts 1 --seed-start "$seed" --dry-run --output "$C/$name/oracle" < /dev/null >> "$L/$name.log" 2>&1
  fi
  python - "$C/$name/oracle_raw/oracle_attempts.jsonl" "$name" <<'PY' | tee -a "$L/results_recentre.txt"
import json, sys
try:
    a = json.loads(open(sys.argv[1]).read().splitlines()[-1])
    q = [v for d in a["final_state"]["joints"].values() for k, v in d.items() if k == "microjoint"]
    mv = [(m[0], round(100 * m[1], 1)) for m in a["moves"] if m[1] > 0.02]
    print(f"RESULT {sys.argv[2]} seed {a['seed']}: {'SUCCESS' if a['saved'] else 'FAIL (' + str(a.get('failure_stage')) + ')'} | frames {a['frames']} | door at the end {q[0] if q else float('nan'):.2f} rad | moves over 2 cm off: {mv or 'none'} | self contact {sorted(a['self_contacts']) or 'none'} | scene contacts {[(k.split('|')[0] + '|' + k.split('/')[-1], v['frames']) for k, v in a['scene_contacts'].items()]}")
except Exception as e:
    print(f"RESULT {sys.argv[2]}: no record ({e})")
PY
}
say "start: finger mode, insertion point -2.55 cm (was -3.05); lane held"
for s in 0 1 2 3 4; do run "fingerR_s$s" "$s" $W; done
for d in -0.015 -0.010 -0.005 0.005 0.010 0.015; do run "probe_fingerR_doff$d" 0 $W ORACLE_T5_PROBE_DOFF=$d; done
say "summary: seeds 0..4 success $(grep -cE '^RESULT fingerR_s[0-4] seed [0-9]: SUCCESS' "$L/results_recentre.txt")/5 | clean insertions (success, no push_insert error) among the 6 offsets: $(grep -E '^RESULT probe_fingerR_' "$L/results_recentre.txt" | grep SUCCESS | grep -vc push_insert)/6"
touch "$M/e3_t5_done"
