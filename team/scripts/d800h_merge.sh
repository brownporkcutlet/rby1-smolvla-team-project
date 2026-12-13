#!/bin/bash
# demo800h = demo800 with the 50 base T9 demonstrations replaced by T9_h12 (push command +1.6 cm). Merge + Jacobian table only: no GPU, no training.
set -u
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; L=$LOGS/d800h; M=$LOGS/markers; S=$RUNS/scripts; EXP=$HOME/datasets/vla_lab_exp; BASE=~/datasets/vla_lab
mkdir -p "$L"
say() { echo "$(date '+%F %T') [d800h] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; }
stop() { say "STOPPED: $1"; echo "$1" > "$M/d800h_stopped"; exit 1; }
disk_gib() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }
MERGED=$EXP/merged/RBY1-T1-T10-demo800h
[[ -e $MERGED ]] && stop "merged set demo800h exists: not touching it"
(( $(disk_gib) >= 17 )) || stop "disk free $(disk_gib) GiB (needs about 7 GB + 10)"
cd ~/lightwheel_rby1_transfer
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
say "start (pid $$), disk free $(disk_gib) GiB"
ionice -c3 nice -n 10 ./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$BASE/T1/oracle" "$EXP/T1_extra50/oracle" "$BASE/T2/oracle" "$EXP/T2_extra50/oracle" "$BASE/T3/oracle" "$EXP/T3_extra50/oracle" "$EXP/T4_pull20/oracle" "$BASE/T5/oracle" "$BASE/T6/oracle" \
             "$EXP/T7_grasp55/oracle" "$EXP/T7g55_extra50/oracle" "$BASE/T8/oracle" "$EXP/T9_h12/oracle" "$EXP/T9_extra50/oracle" "$BASE/T10/oracle" "$EXP/T10_measure50/oracle" \
    --output "$MERGED" < /dev/null > "$L/merge.log" 2>&1
line=$(grep -E "^MERGED .* 800 episodes, .* 10 tasks" "$L/merge.log" | tail -1)
[[ -n $line ]] || stop "merge without a 'MERGED ... 800 episodes ... 10 tasks' line (see $L/merge.log)"
nice -n 10 python "$S/fk_table.py" "$MERGED" "$LOGS/f1/fk_table_demo800h.npz" > "$L/fk_table.out" 2>&1 || stop "Jacobian table for demo800h failed"
say "$line | Jacobian table ready | disk free $(disk_gib) GiB"; touch "$M/d800h_ready"
