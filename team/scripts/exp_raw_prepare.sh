#!/usr/bin/env bash
# Pre-delete checks for the raw camera frames of the two validated experiment sets (T4_pull20, T7_grasp55).
# This script DELETES NOTHING: it verifies the converted + merged datasets, copies every non-image file of the raw
# folder to <name>/oracle_raw_meta, compares the copies file by file, and lists what a later removal would take.
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lerobot-arena
EXP=$HOME/datasets/vla_lab_exp
info() { python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['total_episodes'], d['total_frames'])" "$1/meta/info.json" 2>/dev/null || echo "unreadable"; }
for name in T4_pull20 T7_grasp55; do
  raw=$EXP/$name/oracle_raw; ds=$EXP/$name/oracle; keep=$EXP/$name/oracle_raw_meta; why=""
  [[ -d $raw && ! -L $raw && $(realpath "$raw") == "$raw" ]] || why="$why raw-path"
  [[ $(info "$ds") == 50\ * ]] || why="$why dataset=$(info "$ds")"
  [[ -n $(find "$ds/data" -name '*.parquet' -print -quit 2>/dev/null) ]] || why="$why no-parquet"
  nv=$(find "$ds/videos" -name '*.mp4' 2>/dev/null | wc -l); (( nv > 0 )) || why="$why no-video"
  python - "$EXP/$name/validation.json" <<'PY' || why="$why validation"
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get("episodes") == 50 and d.get("numeric_arrays_exact_to_raw") is True and d.get("all_video_frame_counts_match") is True else 1)
PY
  # every video of the converted dataset decodes (frame count readable)
  badv=0; for v in $(find "$ds/videos" -name '*.mp4'); do ffprobe -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$v" > /dev/null 2>&1 || badv=$((badv+1)); done
  (( badv == 0 )) || why="$why unreadable-videos=$badv"
  ionice -c3 nice -n 15 rsync -a --exclude='first_person/' --exclude='left_hand/' --exclude='right_hand/' "$raw/" "$keep/" || why="$why keep-copy"
  n_keep=$(find "$keep" -mindepth 2 -maxdepth 2 -name success_state.jsonl | wc -l); [[ $n_keep == 50 ]] || why="$why keep-episodes=$n_keep"
  nf=0
  while IFS= read -r -d '' f; do nf=$((nf+1)); cmp -s "$f" "$keep/${f#"$raw"/}" || { why="$why keep-differs:${f#"$raw"/}"; break; }; done \
     < <(find "$raw" -type f -not -path '*/first_person/*' -not -path '*/left_hand/*' -not -path '*/right_hand/*' -print0)
  npng=$(find "$raw" -type f -name '*.png' | wc -l); nother=$(find "$raw" -type f \( -path '*/first_person/*' -o -path '*/left_hand/*' -o -path '*/right_hand/*' \) -not -name '*.png' | wc -l)
  echo "$name: ${why:+NOT READY:$why}${why:-READY} | raw $raw = $(du -sh "$raw" | cut -f1) ($npng png frames in the three camera folders, $nother other files there) | converted: $(info "$ds") episodes/frames, $nv videos all readable | validation ok | kept copy $keep = $(du -sh "$keep" | cut -f1), $nf non-image files identical"
done
for m in RBY1-T1-T10-T4pull20 RBY1-T1-T10-T7grasp55 RBY1-T1-T10-T4pull20-T7grasp55; do
  echo "merged $m: $(info "$EXP/merged/$m") episodes/frames, $(find "$EXP/merged/$m/videos" -name '*.mp4' | wc -l) videos, $(du -sh "$EXP/merged/$m" | cut -f1)"
done
df -BG --output=avail $HOME | tail -1
