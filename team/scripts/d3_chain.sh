#!/usr/bin/env bash
# demo700: collect T2 and T9 (50 more each, TA oracle defaults), merge 700 demonstrations, train with the baseline settings,
# queue the stage-1 evaluations (T2, T3, T9, T10). Every step writes a timed line to logs/baseline_pipeline.log. Nothing is deleted.
#   setsid nohup bash ~/vla_lab_runs/scripts/d3_chain.sh > ~/vla_lab_runs/logs/d3_chain.out 2>&1 < /dev/null &
# Start it in a command that contains nothing else: the pipelines count processes by command line.
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; S=$RUNS/scripts; EXP=~/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
say() { echo "$(date '+%F %T') [demo700] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
stop() { say "CHAIN STOPPED: $1"; echo "$1" > "$M/demo700_chain_stopped"; exit 1; }
say "chain start (pid $$)"
cd ~/lightwheel_rby1_transfer
for v in ORACLE_RECOVER_TASKS ORACLE_T4_PULL ORACLE_T7_GRASP_DY ORACLE_T7_GRASP_DZ ORACLE_T7_PULL ORACLE_T7_POST_DRAWER_RESET ORACLE_T10_GRASP_AXIS ORACLE_T2_GRASP_DEPTH; do unset "$v"; done
[[ -f $M/collect_T2_extra50_done ]] || bash "$S/exp_collect.sh" T2_extra50 T2 50 50 > "$LOGS/T2_extra50_collect.out" 2>&1 < /dev/null
[[ -f $M/collect_T2_extra50_done ]] || stop "T2 collection did not finish: $(cat "$M/collect_T2_extra50_stopped" 2>/dev/null)"
say "T2_extra50 collected and validated; disk free $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) GiB"
[[ -f $M/collect_T9_extra50_done ]] || NEED_GIB=13 RAW_GIB=26 bash "$S/exp_collect.sh" T9_extra50 T9 51 50 > "$LOGS/T9_extra50_collect.out" 2>&1 < /dev/null
[[ -f $M/collect_T9_extra50_done ]] || stop "T9 collection did not finish: $(cat "$M/collect_T9_extra50_stopped" 2>/dev/null)"
say "T9_extra50 collected and validated; disk free $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) GiB"
echo 2 > "$RUNS/MAX_EVAL_LANES"     # the dispatcher itself keeps one lane while markers/train_pending or a training exists
bash "$S/exp_train.sh" demo700 700 collect_T9_extra50_done \
  "$BASE/T1/oracle" "$BASE/T2/oracle" "$EXP/T2_extra50/oracle" "$BASE/T3/oracle" "$EXP/T3_extra50/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" \
  "$EXP/T7_grasp55/oracle" "$BASE/T8/oracle" "$BASE/T9/oracle" "$EXP/T9_extra50/oracle" "$BASE/T10/oracle" "$EXP/T10_measure50/oracle" > "$LOGS/demo700_train.out" 2>&1 < /dev/null
[[ -f $M/train_demo700_done ]] || stop "training did not finish: $(cat "$M/train_demo700_stopped" 2>/dev/null)"
{ printf 'eval_demo700_r1 T10\neval_demo700_r1 T2\neval_demo700_r1 T3\neval_demo700_r1 T9\n'; cat "$LOGS/eval_jobs.txt"; } > "$LOGS/eval_jobs.txt.d3" && mv "$LOGS/eval_jobs.txt.d3" "$LOGS/eval_jobs.txt"
say "training finished; stage-1 evaluations queued first (T10, T2, T3, T9), lanes 2"
touch "$M/demo700_chain_done"
