#!/usr/bin/env bash
# Upload copy of a final-model candidate:  bash make_package.sh <name>      (name = f10, f12, f16, ...)
#   ~/vla_lab_runs/smolvla_<name>/checkpoints/last/pretrained_model  ->  ~/vla_lab_runs/submission/model_<name>/pretrained_model
# Only the pretrained_model folder is copied (training_state is a sibling folder and never included). In train_config.json the two
# paths of this PC (dataset.root, output_dir) are replaced by placeholders; every other file must be byte-identical to the source.
# Nothing is uploaded or pushed. An existing copy is moved aside, not deleted.
set -eu
NAME=${1:?model name, e.g. f12}
RUNS=$HOME/vla_lab_runs; SRC=$RUNS/smolvla_$NAME/checkpoints/last/pretrained_model; DST=$RUNS/submission/model_$NAME
[[ -f $SRC/model.safetensors ]] || { echo "no model at $SRC"; exit 1; }
[[ -e $DST ]] && mv "$DST" "${DST}.prev_$(date +%m%d_%H%M%S)"
mkdir -p "$DST/pretrained_model"
cp -p "$SRC"/* "$DST/pretrained_model/"
python3 - "$DST/pretrained_model/train_config.json" "$NAME" <<'PY'
import json, sys
p, name = sys.argv[1], sys.argv[2]
d = json.load(open(p))
d["dataset"]["root"] = "<DATASET_ROOT>/" + d["dataset"]["root"].rstrip("/").split("/")[-1]
d["output_dir"] = "<OUTPUT_DIR>/smolvla_" + name
s = json.dumps(d, indent=4)
import os
assert os.path.expanduser("~") not in s, "a home path is still in train_config.json"
open(p, "w").write(s + "\n")
print("train_config.json: dataset.root ->", d["dataset"]["root"], "| output_dir ->", d["output_dir"], "| steps", d["steps"], "| seed", d["seed"], "| batch", d["batch_size"])
PY
bad=0
for f in "$SRC"/*; do b=$(basename "$f"); [[ $b == train_config.json ]] && continue
  cmp -s "$f" "$DST/pretrained_model/$b" || { echo "DIFFERENT: $b"; bad=1; }; done
[[ -d $DST/pretrained_model/training_state || -d $DST/training_state ]] && { echo "training_state found in the copy"; bad=1; }
grep -rl "$HOME" "$DST" && { echo "home path found in the copy"; bad=1; } || true
( cd "$DST/pretrained_model" && sha256sum * ) > "$DST/SHA256SUMS.txt"
echo "files: $(ls "$DST/pretrained_model" | wc -l), size: $(du -sh "$DST/pretrained_model" | cut -f1), model.safetensors $(stat -c %s "$DST/pretrained_model/model.safetensors") bytes"
(( bad == 0 )) && echo "PACKAGE OK: $DST/pretrained_model" || { echo "PACKAGE FAILED"; exit 1; }
