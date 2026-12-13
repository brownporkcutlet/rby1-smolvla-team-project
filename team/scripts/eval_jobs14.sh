#!/usr/bin/env bash
# One dispatcher for all remaining evaluations. It reads an ordered job list ("TAG TASK" per line) and keeps at
# most two evaluation simulators running on this PC (counting ones started elsewhere). Every job is the
# unmodified ./vla_lab/eval_smolvla.sh for one task: same seeds, horizons, videos, checkpoints/last as baseline r1.
# When all ten tasks of a TAG exist, its tables are written once (results, failure stages, VRAM, diagnosis).
#   setsid nohup bash ~/vla_lab_runs/scripts/eval_jobs14.sh > ~/vla_lab_runs/logs/eval_jobs14.out 2>&1 < /dev/null &
# Stop launching new jobs: touch ~/vla_lab_runs/NO_NEXT_EVAL     Job list: ~/vla_lab_runs/logs/eval_jobs.txt
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts
JOBS=$LOGS/eval_jobs.txt
# Two simulators normally; one while a training is running or about to start (markers/train_pending),
# because training (6.6 GB) + two evaluations (5 GB each) would not fit in 16 GB of GPU memory.
# ~/vla_lab_runs/MAX_EVAL_LANES (a number) caps the lanes; default 2. A training (train_smolvla.py or train_screen.py) or markers/train_pending means 1.
max_running() {
  local cap; cap=$(cat "$RUNS/MAX_EVAL_LANES" 2>/dev/null); [[ $cap =~ ^[0-9]+$ ]] || cap=2
  if [[ -f $M/train_pending ]] || pgrep -f '^[^ ]*python[^ ]* .*(train_smolvla|train_screen)\.py' > /dev/null; then (( cap > 1 )) && cap=1; fi
  echo "$cap"
}
gpu_used_mib() { local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [[ $v =~ ^[0-9]+$ ]] && echo "$v" || echo 99999; }   # 99999 = nvidia-smi failed: never launch
GPU_LIMIT_MIB=15800; EVAL_GPU_MIB=5300
mkdir -p "$M" "$RUNS/vram"; cd ~/lightwheel_rby1_transfer
say() { echo "$(date '+%F %T') [jobs] $*" | tee -a "$LOGS/baseline_pipeline.log"; }
avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
n_running() { pgrep -fc '^[^ ]*python[^ ]* [^ ]*eval_smolvla\.py --task' || true; }
policy_of() {
  case $1 in
    eval_t4pull20_r*)  echo "$RUNS/smolvla_t4pull20/checkpoints/last/pretrained_model" ;;
    eval_t7grasp55_r*) echo "$RUNS/smolvla_t7grasp55/checkpoints/last/pretrained_model" ;;
    eval_combo_r*)     echo "$RUNS/smolvla_t4pull20_t7grasp55/checkpoints/last/pretrained_model" ;;
    eval_t10graspY_r*) echo "$RUNS/smolvla_t10graspY/checkpoints/last/pretrained_model" ;;
    eval_t3x100_r*)    echo "$RUNS/smolvla_t3x100/checkpoints/last/pretrained_model" ;;
    eval_demo700_r*)   echo "$RUNS/smolvla_demo700/checkpoints/last/pretrained_model" ;;
    eval_f2vlm_r*)     echo "$RUNS/smolvla_f2vlm/checkpoints/last/pretrained_model" ;;
    eval_f1fk_r*)      echo "$RUNS/smolvla_f1fk/checkpoints/last/pretrained_model" ;;
    eval_m3_r*)        echo "$RUNS/smolvla_m3/checkpoints/last/pretrained_model" ;;
    eval_f3_r*)        echo "$RUNS/smolvla_f3/checkpoints/last/pretrained_model" ;;
    eval_f1b_r*)       echo "$RUNS/smolvla_f1b/checkpoints/last/pretrained_model" ;;
    eval_f4_r*)        echo "$RUNS/smolvla_f4/checkpoints/last/pretrained_model" ;;
    eval_diagS0_r*)    echo "$RUNS/diag_screen_S0/checkpoints/last/pretrained_model" ;;   # diagnostic models (H7 gate 2), T3 only, never a submission
    eval_diagH7_r*)    echo "$RUNS/diag_h7_recover/checkpoints/last/pretrained_model" ;;
    eval_diagH7n10_r*) echo "$RUNS/diag_h7_recover/checkpoints/last/pretrained_model" ;;   # same diagnostic model, n_action_steps 10
    eval_baseline_r*|eval_n10_r*) echo "$RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model" ;;
    *)   # generic: eval_<name>_r<k> always means ~/vla_lab_runs/smolvla_<name> (never the baseline, also before that training exists)
         local n=${1#eval_}; n=${n%_r[0-9]*}; echo "$RUNS/smolvla_$n/checkpoints/last/pretrained_model" ;;
  esac
}
extra_of() { case $1 in eval_n10_*|eval_diagH7n10_*) echo "--n-action-steps 10" ;; *) echo "" ;; esac; }
done_task() { [[ -f $RUNS/$1/$2/summary.json ]]; }
render_ok() {   # the task's cameras were checked against the baseline data in this boot with this driver (render_guard.sh)
  [[ $(cat "$M/render_ok_$1" 2>/dev/null) == "$(cat /proc/sys/kernel/random/boot_id) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" ]]
}
ready() {   # a model is usable only after its training log says so
  case $1 in
    eval_combo_r*)     grep -q 'End of training' "$LOGS/train_t4pull20_t7grasp55.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_t10graspY_r*) grep -q 'End of training' "$LOGS/train_t10graspY.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_t3x100_r*)    grep -q 'End of training' "$LOGS/train_t3x100.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_demo700_r*)   [[ -f $M/train_demo700_done ]] && grep -q 'End of training' "$LOGS/train_demo700.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_f2vlm_r*)     [[ -f $M/train_f2vlm_done ]] && grep -q 'End of training' "$LOGS/train_f2vlm.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_f1fk_r*)      [[ -f $M/train_f1fk_done ]] && grep -q 'End of training' "$LOGS/train_f1fk.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_m3_r*)        [[ -f $M/train_m3_done ]] && grep -q 'End of training' "$LOGS/train_m3.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_f3_r*)        [[ -f $M/train_f3_done ]] && grep -q 'End of training' "$LOGS/train_f3.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_f1b_r*)       [[ -f $M/train_f1b_done ]] && grep -q 'End of training' "$LOGS/train_f1b.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_f4_r*)        [[ -f $M/train_f4_done ]] && grep -q 'End of training' "$LOGS/train_f4.log" 2>/dev/null && [[ -d $(policy_of "$1") ]] ;;
    eval_diagS0_r*)    [[ -f $M/screen_S0_done && -d $(policy_of "$1") ]] ;;
    eval_diagH7_r*|eval_diagH7n10_r*)    [[ -f $M/h7_train_done && -d $(policy_of "$1") ]] ;;
    *) local n=${1#eval_}; n=${n%_r[0-9]*}
       if [[ $(policy_of "$1") == "$RUNS/smolvla_t1_t10/"* ]]; then [[ -d $(policy_of "$1") ]]
       else   # generic training: only after its own end marker (a 'last' link also exists mid-run)
         [[ -f $M/train_${n}_done ]] && grep -q 'End of training' "$LOGS/train_$n.log" 2>/dev/null && [[ -d $(policy_of "$1") ]]; fi ;;
  esac
}
need_gib() { case $1 in T9|T5) echo 16 ;; *) echo 8 ;; esac; }   # the T9 / T5 scenes took up to 12 GB: never two of them at once

finals() {   # tag
  local tag=$1 out=$RUNS/$1 T
  [[ -f $M/${tag}_done ]] && return
  for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do done_task "$tag" "$T" || return; done
  local bad
  bad=$(python - "$out" <<'PY'
import json, sys, glob, os
o = []
for i in range(1, 11):
    d = os.path.join(sys.argv[1], f"T{i}")
    ep = json.load(open(os.path.join(d, "episodes.json"))); z = len(glob.glob(os.path.join(d, "episode_seed*.npz")))
    if len(ep) != 50 or z != 50 or len({e["seed"] for e in ep}) != 50:
        o.append(f"T{i}:{len(ep)}/{z}")
print(" ".join(o))
PY
)
  [[ -z $bad ]] && say "$tag: every task has exactly 50 distinct episodes" || say "$tag WARNING: episode counts are not 50: $bad"
  ./run_python.sh vla_lab/scripts/eval_summary.py --output "$out" < /dev/null > "$LOGS/${tag}_results.txt" 2>&1
  python vla_lab/scripts/failure_analysis.py --eval "$out" --md "$LOGS/${tag}_failure_analysis.md" < /dev/null > "$LOGS/${tag}_failure_analysis.txt" 2>&1
  python "$S/vram_by_condition.py" "$tag" > "$LOGS/${tag}_vram_summary.txt" 2>&1
  local n=""; [[ $tag == eval_n10_* ]] && n="--n-action-steps 10"
  nice -n 10 python "$S/diagnose_eval.py" --eval "$out" $n < /dev/null > "$LOGS/${tag}_diagnose.out" 2>&1
  cp -p "$LOGS/${tag}_results.txt" "$LOGS/${tag}_failure_analysis.txt" "$LOGS/${tag}_vram_summary.txt" "$out/" 2>/dev/null
  touch "$M/${tag}_done"
  say "$tag finished: $(grep -E '^macro' "$LOGS/${tag}_results.txt" | tail -1) | $(head -1 "$LOGS/${tag}_vram_summary.txt" | cut -c1-140)"
}

say "start (pid $$, dispatcher v14): $(grep -c . "$JOBS") jobs in $JOBS; simulators already running $(n_running)"
declare -A PID TAGOF TASKOF T0
# tasks that were already finished when this dispatcher started: mark them quietly
for f in "$RUNS"/eval_*_r[0-9]*/T*/summary.json; do
  [[ -f $f ]] || continue; T=$(basename "$(dirname "$f")"); tag=$(basename "$(dirname "$(dirname "$f")")"); touch "$M/${tag}_${T}_done"
done
while :; do
  # evaluations started by an earlier dispatcher that finish now
  for f in "$RUNS"/eval_*_r[0-9]*/T*/summary.json; do
    [[ -f $f ]] || continue; T=$(basename "$(dirname "$f")"); tag=$(basename "$(dirname "$(dirname "$f")")")
    [[ -n ${PID[$tag/$T]:-} ]] && continue      # one of mine: reported below with its duration
    if [[ ! -f $M/${tag}_${T}_done ]]; then
      touch "$M/${tag}_${T}_done"
      say "$tag $T done (started by the previous dispatcher): $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['successes'],'/',d['episodes'])" "$f")"
    fi
  done
  # finished jobs
  for k in "${!PID[@]}"; do
    if ! kill -0 "${PID[$k]}" 2>/dev/null; then
      tag=${TAGOF[$k]}; T=${TASKOF[$k]}
      if done_task "$tag" "$T"; then
        say "$tag $T done in $(( ($(date +%s)-${T0[$k]})/60 )) min: $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['successes'],'/',d['episodes'])" "$RUNS/$tag/$T/summary.json")"
        touch "$M/${tag}_${T}_done"
        finals "$tag"
      else
        say "ERROR: $tag $T ended WITHOUT summary.json (see $LOGS/${tag}_${T}.log); it is not retried"
        echo "$tag $T" >> "$M/eval_jobs_errors"
      fi
      unset "PID[$k]" "TAGOF[$k]" "TASKOF[$k]" "T0[$k]"
    fi
  done
  # anything left to do?
  for tag in $(ls "$RUNS" | grep -E '^eval_.*_r[0-9]+$'); do [[ -f $M/${tag}_done ]] || finals "$tag"; done   # also covers jobs started by an earlier dispatcher
  if [[ ! -s $JOBS && ${#PID[@]} -eq 0 ]] && (( $(n_running) == 0 )); then break; fi
  # launch one job if a simulator slot and the memory for it are free
  if [[ -s $JOBS && ! -f $RUNS/NO_NEXT_EVAL ]] && (( $(n_running) < $(max_running) )) && (( $(gpu_used_mib) + EVAL_GPU_MIB <= GPU_LIMIT_MIB )); then
    av=$(avail_gib); pick=""
    while read -r tag T; do
      [[ -z ${tag:-} ]] && continue
      if done_task "$tag" "$T"; then sed -i "/^$tag $T\$/d" "$JOBS"; continue; fi
      ready "$tag" || continue
      render_ok "$T" || continue
      if (( av >= $(need_gib "$T") )); then pick="$tag $T"; break; fi
    done < <(cat "$JOBS")
    if [[ -n $pick ]]; then
      read -r tag T <<< "$pick"
      sed -i "/^$tag $T\$/d" "$JOBS"
      out=$RUNS/$tag
      if [[ -d $out/$T ]]; then   # unfinished leftovers of an earlier run are kept aside, never mixed in
        mkdir -p "${out}_partial"; mv "$out/$T" "${out}_partial/${T}_$(date +%m%d_%H%M%S)"; say "moved unfinished $tag $T to ${out}_partial"
      fi
      mkdir -p "$out"
      say "$tag $T start (MemAvailable ${av} GiB, simulators running $(n_running))"
      # shellcheck disable=SC2046
      setsid python vla_lab/scripts/vram_monitor.py --out "$RUNS/vram/${tag}_${T}.csv" -- \
          ./vla_lab/eval_smolvla.sh --policy-path "$(policy_of "$tag")" --output "$out" --tasks "$T" $(extra_of "$tag") \
          < /dev/null > "$LOGS/${tag}_${T}.log" 2>&1 &
      k="$tag/$T"; PID[$k]=$!; TAGOF[$k]=$tag; TASKOF[$k]=$T; T0[$k]=$(date +%s)
      sleep 90    # let the simulator appear and load before the next decision
      pgrep -f "eval_smolvl[a].py --task $T --policy-path $(policy_of "$tag") --output $out" | head -1 > "$RUNS/vram/${tag}_${T}.pid"
      continue
    fi
  fi
  sleep 30
done
say "job list empty and nothing running: dispatcher ends"
