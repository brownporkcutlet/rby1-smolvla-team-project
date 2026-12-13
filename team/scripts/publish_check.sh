#!/usr/bin/env bash
# Runs the evaluation command of team/eval_command.txt inside a given checkout (the local publish stage, or a fresh clone from GitHub):
#   REPO=<checkout> [NAME=f12] [TASK=T4] [N=3] bash publish_check.sh
# The model is the one INSIDE the checkout (team/model/pretrained_model); its checksums are verified against team/model/SHA256SUMS.txt
# first. Runs as the second simulator: sets NO_NEXT_EVAL while it waits and runs, starts when at most one evaluation is running.
# Output: <checkout>/../check_<basename>/{eval, eval.log, compare.txt}; actions are compared with eval_<NAME>_r1's records.
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; REPO=$(cd "${REPO:?checkout}" && pwd); NAME=${NAME:-f12}; TASK=${TASK:-T4}; N=${N:-3}
REF=$RUNS/eval_${NAME}_r1; OUT=$(dirname "$REPO")/check_$(basename "$REPO"); MODEL=$REPO/team/model/pretrained_model
say() { echo "$(date '+%F %T') [publish-check] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
n_eval() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
[[ -f $RUNS/NO_NEXT_EVAL ]] && { say "STOPPED: NO_NEXT_EVAL is already set by something else"; exit 1; }
[[ -d $REF/$TASK ]] || { say "STOPPED: no reference $REF/$TASK"; exit 1; }
( cd "$MODEL" && sha256sum -c ../SHA256SUMS.txt > /dev/null 2>&1 ) || { say "STOPPED: model files in $REPO do not match SHA256SUMS.txt (LFS not pulled?)"; exit 1; }
CMD=$(grep -E '^\./vla_lab/eval_smolvla\.sh ' "$REPO/team/eval_command.txt" | head -1)
[[ $CMD == *'--policy-path "$(pwd)/team/model/pretrained_model"'*'--output <EVAL_DIR>'* ]] || { say "STOPPED: unexpected command line in team/eval_command.txt: $CMD"; exit 1; }
[[ $(cat "$M/render_ok_$TASK" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)" ]] || { say "STOPPED: no render check of $TASK for this boot"; exit 1; }
touch "$RUNS/NO_NEXT_EVAL"; HELD=1
say "start (pid $$): $REPO at $(git -C "$REPO" rev-parse --short HEAD), checksums OK; waits until at most one evaluation runs, then $N episodes of $TASK"
while (( $(n_eval) > 1 )); do sleep 15; done
(( $(gpu) + 5300 <= 15800 )) || { say "STOPPED: GPU used $(gpu) MiB, no room"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
mkdir -p "$OUT"; [[ -e $OUT/eval ]] && mv "$OUT/eval" "$OUT/eval_prev_$(date +%m%d_%H%M%S)"; cd "$REPO"
export RBY1_REPOS_ROOT=$HOME      # the checkout has no sibling repositories of its own (the override the course README documents)
RUN=${CMD/<EVAL_DIR>/\"$OUT/eval\"}" --tasks \"$TASK\" --episodes $N"
echo "$RUN" > "$OUT/command.txt"
t0=$(date +%s); eval "$RUN" > "$OUT/eval.log" 2>&1; rc=$?
release
python - "$OUT/eval/$TASK" "$REF/$TASK" "$N" > "$OUT/compare.txt" 2>&1 <<'PY'
import sys, numpy as np
from pathlib import Path
a, b, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for s in range(100000, 100000 + n):
    x, y = np.load(a / f"episode_seed{s}.npz", allow_pickle=True), np.load(b / f"episode_seed{s}.npz", allow_pickle=True)
    A, B = x["actions"], y["actions"]; m = min(len(A), len(B)); d = np.abs(A[:m] - B[:m]).max(axis=1)
    print(f"seed {s}: checkout success {bool(x['success'])} ({len(A)} steps), original success {bool(y['success'])} ({len(B)} steps), first-chunk (50 steps) max |action diff| {d[:50].max():.2e}")
PY
say "done rc=$rc in $(( ($(date +%s)-t0)/60 )) min ($(tail -1 "$OUT/eval.log" | cut -c1-80)): $(tr '\n' '|' < "$OUT/compare.txt" | cut -c1-600)"
