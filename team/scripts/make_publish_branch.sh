#!/usr/bin/env bash
# Local staging of what will be published (NO network access here; pushing is a separate, explicit step):
#   bash make_publish_branch.sh <model name, e.g. f12>
# ~/vla_lab_runs/submission/publish_stage/repo is a local clone of the checkout. Its branch 'main' is rebuilt as
#   course main (merge-base of main and team-submit)
#   + 1 commit: vla_lab/scripts/oracle.py as on team-submit
#   + 1 commit: team/ as on team-submit
#   + 1 commit: team/model/pretrained_model (upload copy built by make_package.sh; model.safetensors through Git LFS) + SHA256SUMS.txt
# Author and committer are the stage clone's own user.name / user.email (GitHub noreply address). The working history (team-exp,
# team-submit) is not touched. A previous stage branch is kept as main_prev_<time>.
set -eu
NAME=${1:?model name}
RUNS=$HOME/vla_lab_runs; SRC=$HOME/lightwheel_rby1_transfer; ST=$RUNS/submission/publish_stage/repo; PKG=$RUNS/submission/model_$NAME
[[ -f $PKG/pretrained_model/model.safetensors && -f $PKG/SHA256SUMS.txt ]] || { echo "run make_package.sh $NAME first"; exit 1; }
cd "$ST"
git config user.email | grep -q 'users.noreply.github.com$' || { echo "stage user.email is not a GitHub noreply address"; exit 1; }
git fetch -q local team-submit main
BASE=$(git merge-base local/main FETCH_HEAD 2>/dev/null || git -C "$SRC" merge-base main team-submit); TIP=$(git rev-parse local/team-submit)
[[ -z $(git diff --name-only "$BASE" "$TIP" | grep -vE '^(team/|vla_lab/scripts/oracle\.py$)') ]] || { echo "team-submit differs from main outside team/ and oracle.py"; exit 1; }
git rev-parse -q --verify main > /dev/null && git branch -f "main_prev_$(date +%m%d_%H%M%S)" main
git checkout -q -B main "$BASE"
git lfs install --local > /dev/null
msg() { printf '%s\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n' "$1"; }
git checkout -q "$TIP" -- vla_lab/scripts/oracle.py
git commit -q -m "$(msg "oracle: environment-variable switches for the demonstration experiments (defaults reproduce the course oracle)")"
git checkout -q "$TIP" -- team
git commit -q -m "$(msg "team: study scripts, notes, reproduction guide and evaluation command (RB-Y1 SmolVLA success-rate study)")"
mkdir -p team/model/pretrained_model
cp -p "$PKG"/pretrained_model/* team/model/pretrained_model/; cp -p "$PKG/SHA256SUMS.txt" team/model/
printf 'pretrained_model/model.safetensors filter=lfs diff=lfs merge=lfs -text\n' > team/model/.gitattributes
git add team/model
git commit -q -m "$(msg "team/model: final model ${NAME^^} (pretrained_model only; model.safetensors with Git LFS)")"
echo "main -> $(git rev-parse --short HEAD) on course main $(git rev-parse --short "$BASE")"; git log --format='  %h %an <%ae> %s' "$BASE"..HEAD
echo "LFS files:"; git lfs ls-files -s
echo "differences from team-submit outside team/model: $(git diff --name-only "$TIP" HEAD | grep -v '^team/model/' | wc -l)"
( cd team/model/pretrained_model && sha256sum -c ../SHA256SUMS.txt | tr '\n' ' ' ); echo
git log --format='%ae%n%ce' "$BASE"..HEAD | sort -u | tr '\n' ' '; echo
echo "home paths in the three commits: $(git log -p "$BASE"..HEAD -- . ':(exclude)team/model/pretrained_model/model.safetensors' | grep -c "$(basename "$HOME")" || true)"
