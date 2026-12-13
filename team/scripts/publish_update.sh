#!/usr/bin/env bash
# Adds ONE ordinary commit to the already published branch (no rebuild, no force push):
#   bash publish_update.sh "commit subject"            # stages the commit locally in publish_stage/repo and shows it
#   PUSH=1 bash publish_update.sh "commit subject"     # ... and pushes it (fast-forward only) to the remote 'github'
# The commit takes team/ (except team/model) from the local branch team-submit of the working checkout. Files are added or changed;
# a file is removed only when named in REMOVE. Changes already staged by hand (e.g. the root README.md) go into the same commit. Author and committer are the stage clone's GitHub noreply identity.
set -eu
MSG=${1:?commit subject}
ST=$HOME/vla_lab_runs/submission/publish_stage/repo; cd "$ST"
[[ $(git rev-parse --abbrev-ref HEAD) == main ]] || { echo "stage is not on main"; exit 1; }
git config user.email | grep -q 'users.noreply.github.com$' || { echo "stage user.email is not a GitHub noreply address"; exit 1; }
git fetch -q local team-submit; TIP=$(git rev-parse FETCH_HEAD)
[[ -z $(git diff --name-only "$(git merge-base HEAD "$TIP")" "$TIP" | grep -vE '^(team/|vla_lab/scripts/oracle\.py$)') ]] || { echo "team-submit changes files outside team/ and oracle.py"; exit 1; }
git checkout -q "$TIP" -- team
# files to take away are named explicitly (REMOVE="team/a team/b"); only inside team/, never the model, only if team-submit no longer has them
for f in ${REMOVE:-}; do
  [[ $f == team/* && $f != team/model/* ]] || { echo "REMOVE: $f is not a removable path"; git reset -q --hard HEAD; exit 1; }
  git cat-file -e "$TIP:$f" 2>/dev/null && { echo "REMOVE: $f still exists on team-submit"; git reset -q --hard HEAD; exit 1; }
  git rm -q "$f"
done
if git diff --cached --quiet; then echo "nothing to update"; exit 0; fi
git grep --cached -nI -E "$(basename "$HOME")|[A-Za-z0-9._-]+@[a-z0-9.-]+\.ac\.kr|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}" -- team && { echo "personal path or secret in the staged files: not committing"; git reset -q --hard HEAD; exit 1; } || true
git commit -q -m "$(printf '%s\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n' "$MSG")"
git show --stat --format='%h %an <%ae> %s' HEAD | head -12
( cd team/model/pretrained_model && sha256sum -c ../SHA256SUMS.txt > /dev/null ) && echo "model files unchanged (checksums OK)"
if [[ ${PUSH:-0} == 1 ]]; then
  git -c credential.helper= -c credential.helper='!gh auth git-credential' push github main 2>&1 | tail -2
fi
