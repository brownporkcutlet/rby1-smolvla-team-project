#!/usr/bin/env bash
# M3 full training: starts automatically when the F4 training has ended and the M3 merged dataset is ready.
# Setting rule (fixed in logs/predictions_resume_1207.md): F2 setting (VLM trained too) if, at that moment, all ten F2 tasks are
# finished and F2 meets the replacement criterion (ten-task mean >= final model's round mean + 2 points, T4 >= 44, T7 >= 26);
# otherwise the final model's setting. Stage 1 = T1, T2, T5, queued by priority.
# New evaluations are held from the moment both conditions hold until the training has started; released here, also on failure.
#   setsid nohup bash ~/vla_lab_runs/scripts/m3_train_chain.sh > ~/vla_lab_runs/logs/m3_train_chain.out 2>&1 < /dev/null &
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp
DATA=$EXP/merged/RBY1-T1-T10-m3
say() { echo "$(date '+%F %T') [m3-train] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
HELD=0
release() { (( HELD )) && [[ -f $RUNS/NO_NEXT_EVAL ]] && mv "$RUNS/NO_NEXT_EVAL" "$M/NO_NEXT_EVAL_released_$(date +%H%M%S)"; HELD=0; }
trap release EXIT
say "start (pid $$): waits for the end of the F4 training and for the M3 merged dataset"
until [[ -f $M/train_f4_done || -f $M/train_f4_stopped ]] && [[ -f $M/m3_merge_done || -f $M/m3_collect_stopped ]]; do sleep 30; done
[[ -f $M/m3_merge_done && -f $DATA/meta/info.json ]] || { say "STOPPED: the M3 dataset is not available ($(cat "$M/m3_collect_stopped" 2>/dev/null))"; exit 1; }
[[ -f $RUNS/NO_NEXT_EVAL ]] || { touch "$RUNS/NO_NEXT_EVAL"; HELD=1; }
while pgrep -f '^[^ ]*python[^ ]* .*(train_smolvla|train_screen)\.py' > /dev/null; do sleep 5; done
RULE=$(python3 - <<'PY'
import json
from pathlib import Path
R = Path.home() / "vla_lab_runs"; T = [f"T{i}" for i in range(1, 11)]
def tot(tag):
    v = {}
    for t in T:
        f = R / tag / t / "summary.json"
        if not f.exists(): return None
        v[t] = json.loads(f.read_text())["successes"]
    return v
f2 = tot("eval_f2vlm_r1"); combo = [x for x in (tot(f"eval_combo_r{k}") for k in (1, 2, 3)) if x]
if not f2:
    print("combo|F2's ten tasks are not finished")
else:
    cm = sum(sum(x.values()) for x in combo) / len(combo) / 5; fm = sum(f2.values()) / 5
    ok = fm >= cm + 2 and f2["T4"] >= 44 and f2["T7"] >= 26
    print(("f2" if ok else "combo") + f"|F2 ten-task mean {fm:.1f}% (total {sum(f2.values())}), final model {cm:.1f}% over {len(combo)} complete round(s), F2 T4 {f2['T4']}, T7 {f2['T7']}")
PY
)
SET=${RULE%%|*}; say "setting rule: ${RULE#*|} -> $SET setting"
echo "$SET" > "$LOGS/m3_setting.txt"
Q='^(eval_f1b_r1|eval_baseline_r3|eval_combo_r3) '
if [[ $SET == f2 ]]; then
  MIN_DISK_GIB=20 STAGE1_BEFORE="$Q" bash "$S/full_train.sh" m3 "$DATA" 9.5 "T1 T2 T5" --policy.train_expert_only=false > "$LOGS/m3_train.out" 2>&1 < /dev/null &
else
  MIN_DISK_GIB=20 STAGE1_BEFORE="$Q" bash "$S/full_train.sh" m3 "$DATA" 7.0 "T1 T2 T5" > "$LOGS/m3_train.out" 2>&1 < /dev/null &
fi
TP=$!
until grep -q "training start\|STOPPED" "$LOGS/m3_train.out" 2>/dev/null; do sleep 5; done
sleep 60
release; say "M3 training $(grep -q 'training start' "$LOGS/m3_train.out" && echo started || echo "did NOT start: $(grep STOPPED "$LOGS/m3_train.out" | tail -1 | cut -c1-200)") ($SET setting); evaluation hold released"
wait $TP
