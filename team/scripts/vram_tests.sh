#!/usr/bin/env bash
# VRAM / step-time test of what is trained in SmolVLA (NOT a training run: 80 steps each, no checkpoint, temp output).
# batch 16, seed 1000, baseline dataset; only freeze_vision_encoder / train_expert_only change.
#   A  baseline            freeze_vision_encoder=true   train_expert_only=true
#   B  vision "unfrozen"   freeze_vision_encoder=false  train_expert_only=true
#   C  VLM text layers     freeze_vision_encoder=true   train_expert_only=false
#   D  both                freeze_vision_encoder=false  train_expert_only=false
# Phase 1 runs when one evaluation slot is free (cap = what is left under 16 GB next to the running evaluation);
# configurations that do not fit there are repeated in phase 2 when both slots are free (cap 15 GB).
# The evaluation dispatcher is held with NO_NEXT_EVAL only while a slot is needed; running evaluations are not touched.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
RUNS=~/vla_lab_runs; LOGS=$RUNS/logs; M=$LOGS/markers; T=$RUNS/vram_tests
export HF_HUB_OFFLINE=1
DATA=~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle
say() { echo "$(date '+%F %T') [vram-test] $*" | tee -a "$LOGS/exp_pipeline.log" >> "$LOGS/baseline_pipeline.log"; tail -1 "$LOGS/exp_pipeline.log"; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
nev() { pgrep -fc 'eval_smolvl[a].py --task' || true; }
cd ~/lightwheel_rby1_transfer
one() {   # name fve teo phase
  local name=$1 fve=$2 teo=$3 ph=$4 used cap out
  used=$(gpu); cap=$(python -c "print(round(min(15.0, (15800 - $used) / 1024 - 0.7), 1))")
  out=$T/${name}_p${ph}_$(date +%H%M%S)
  say "phase $ph, $name (freeze_vision_encoder=$fve train_expert_only=$teo): GPU used before $used MiB, cap for this process $cap GB"
  choom -n 1000 -- python vla_lab/scripts/vram_monitor.py --out "$T/${name}_p${ph}.csv" -- \
    ./run_python.sh vla_lab/scripts/train_smolvla.py --max-vram-gb "$cap" -- \
      --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --policy.scheduler_decay_steps=25000 \
      --dataset.repo_id=local/RBY1-T1-T10-Oracle --dataset.root="$DATA" \
      --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
      --batch_size=16 --steps=80 --save_freq=1000000 --save_checkpoint=false --log_freq=10 --num_workers=4 --seed=1000 --wandb.enable=false \
      --policy.freeze_vision_encoder="$fve" --policy.train_expert_only="$teo" --output_dir="$out" < /dev/null > "$T/${name}_p${ph}.log" 2>&1
  local rc=$? log=$T/${name}_p${ph}.log
  local res="rc=$rc | $(grep -oE 'num_learnable_params=[0-9]+ \([^)]*\)' "$log" | tail -1) | $(grep -oE 'num_total_params=[0-9]+ \([^)]*\)' "$log" | tail -1) | $(grep -E '^PEAK' "$log" | tail -1) | step time (updt_s, last logs): $(grep -oE 'updt_s:[0-9.]+' "$log" | tail -5 | tr '\n' ' ') | $(grep -E '^VRAM ' "$log" | tail -1 | cut -c1-160)"
  if grep -q 'End of training' "$log"; then say "$name phase $ph FITS: $res"; echo "$name fits phase $ph cap $cap" >> "$T/results.txt"; return 0; fi
  say "$name phase $ph DID NOT FINISH: $res | $(grep -E 'OutOfMemory|out of memory|Error' "$log" | tail -1 | cut -c1-200)"; echo "$name failed phase $ph cap $cap" >> "$T/results.txt"; return 1
}
say "start (pid $$): holding the next evaluation slot"
touch "$RUNS/NO_NEXT_EVAL"
while (( $(nev) > 1 )); do sleep 20; done
sleep 20
redo=()
one A_baseline true true 1 || redo+=("A_baseline true true")
one B_vision_unfrozen false true 1 || redo+=("B_vision_unfrozen false true")
one C_vlm_text true false 1 || redo+=("C_vlm_text true false")
one D_both false false 1 || redo+=("D_both false false")
if (( ${#redo[@]} == 0 )); then rm -f "$RUNS/NO_NEXT_EVAL"; say "all four fit next to one evaluation; dispatcher released"; touch "$M/vram_tests_done"; exit 0; fi
say "phase 2 needed for: ${redo[*]} ; letting one short evaluation run first, then waiting for both slots to be free"
rm -f "$RUNS/NO_NEXT_EVAL"
n=0; while (( $(nev) < 2 )) && (( n++ < 20 )); do sleep 30; done     # the dispatcher starts the next job (up to 10 min)
touch "$RUNS/NO_NEXT_EVAL"
while (( $(nev) > 0 )); do sleep 20; done
sleep 20
for r in "${redo[@]}"; do read -r name fve teo <<< "$r"; one "$name" "$fve" "$teo" 2; done
rm -f "$RUNS/NO_NEXT_EVAL"; say "phase 2 done; dispatcher released"; touch "$M/vram_tests_done"
