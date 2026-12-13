#!/usr/bin/env bash
# Clean-folder check of the submission (coordinator, 2026-12-12 04:20): a clone of branch team-submit + the upload copy of the model NAME (default f12)
# (train_config.json paths replaced; built by make_package.sh) must run the evaluation command as written. 3 episodes of T4, compared with
# eval_<NAME>_r1's records. The clone is first moved to the current tip of team-submit (fetch from the local repository, nothing remote).
# Holds the dispatcher (NO_NEXT_EVAL) only while it waits and runs; starts when at most one evaluation is still running.
#   NAME=f12 setsid nohup bash ~/vla_lab_runs/scripts/submit_check.sh > ~/vla_lab_runs/logs/submit_check.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; C=$RUNS/submission/clone_check; NAME=${NAME:-f12}; MODEL=$RUNS/submission/model_$NAME/pretrained_model; REF=$RUNS/eval_${NAME}_r1
TASK=${TASK:-T4}; N=${N:-3}
say() { echo "$(date '+%F %T') [submit-check] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
n_eval() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
[[ -f $RUNS/NO_NEXT_EVAL ]] && { say "STOPPED: NO_NEXT_EVAL is already set by something else"; exit 1; }
[[ -f $MODEL/model.safetensors && -d $REF/$TASK ]] || { say "STOPPED: no package $MODEL or no reference $REF/$TASK"; exit 1; }
git -C "$C/repo" fetch -q origin team-submit && git -C "$C/repo" checkout -q --detach FETCH_HEAD || { say "STOPPED: the clone could not be moved to team-submit"; exit 1; }
# the course scripts re-point the two .assets links on every machine; anything else changed in the clone is an error
[[ -z $(git -C "$C/repo" status --porcelain --untracked-files=no | grep -vE '^ M \.assets/(lightwheel|rby1)$') ]] || { say "STOPPED: the clone has local changes"; exit 1; }
HEADC=$(git -C "$C/repo" rev-parse --short HEAD)
[[ $(cat "$M/render_ok_$TASK" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)" ]] || { say "STOPPED: no render check of $TASK for this boot"; exit 1; }
touch "$RUNS/NO_NEXT_EVAL"; HELD=1
say "start (pid $$): model $NAME, clone at $HEADC; waits for the running evaluations to end, then $N episodes of $TASK from the clean clone"
# runs as the second simulator: waits until at most one evaluation is left (the hold keeps the dispatcher from starting another)
while (( $(n_eval) > 1 )); do sleep 15; done
(( $(gpu) + 5300 <= 15800 )) || { say "STOPPED: GPU used $(gpu) MiB, no room"; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
[[ -e $C/eval ]] && mv "$C/eval" "$C/eval_prev_$(date +%m%d_%H%M%S)"; cd "$C/repo"
# the clone has no sibling repositories of its own: point it at this machine's (the override the course README documents)
export RBY1_REPOS_ROOT=$HOME
t0=$(date +%s)
./vla_lab/eval_smolvla.sh --policy-path "$MODEL" --output "$C/eval" --tasks "$TASK" --episodes "$N" --n-action-steps 50 > "$C/eval.log" 2>&1; rc=$?
release
python - "$C/eval/$TASK" "$REF/$TASK" "$N" > "$C/compare.txt" 2>&1 <<'PY'
import sys, numpy as np
from pathlib import Path
a, b, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for s in range(100000, 100000 + n):
    x, y = np.load(a / f"episode_seed{s}.npz", allow_pickle=True), np.load(b / f"episode_seed{s}.npz", allow_pickle=True)
    A, B = x["actions"], y["actions"]; m = min(len(A), len(B)); d = np.abs(A[:m] - B[:m]).max(axis=1)
    first = int(np.argmax(d > 1e-6)) if (d > 1e-6).any() else -1
    print(f"seed {s}: clone success {bool(x['success'])} ({len(A)} steps), original success {bool(y['success'])} ({len(B)} steps), "
          f"max |action diff| {d.max():.2e}, first step differing by > 1e-6: {first}, first-chunk (50 steps) max diff {d[:50].max():.2e}")
PY
cp -p "$C/compare.txt" "$C/compare_$NAME.txt"
say "done ($NAME, clone $HEADC) rc=$rc in $(( ($(date +%s)-t0)/60 )) min: $(tr '\n' '|' < "$C/compare.txt" | cut -c1-700)"
