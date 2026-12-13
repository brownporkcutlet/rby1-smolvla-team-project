#!/usr/bin/env bash
# Submission branch 'team-submit' = team-exp + ONE commit that puts the two .assets symlinks back to main's targets.
# (Commit ac984b7 carried the links as the installer re-pointed them on this PC; the assets themselves are unchanged.)
# Built with git plumbing on a temporary index: the working tree, the real index and HEAD of the checkout are not touched,
# so running collections / evaluations are not affected. Never pushes. Re-run after every new commit on team-exp.
#   bash make_submit_branch.sh [repository]
set -eu
REPO=${1:-$HOME/lightwheel_rby1_transfer}; cd "$REPO"
BASE=$(git rev-parse team-exp); MAIN=$(git merge-base main team-exp)
export GIT_INDEX_FILE=$(mktemp); trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git read-tree "$BASE"
for l in .assets/lightwheel .assets/rby1; do
  blob=$(git ls-tree "$MAIN" "$l" | awk '{print $3}'); [[ -n $blob ]] || { echo "no $l in main"; exit 1; }
  git update-index --cacheinfo "120000,$blob,$l"
done
TREE=$(git write-tree)
COMMIT=$(git commit-tree "$TREE" -p "$BASE" -m "assets: links back to the course repository's targets (as on main)

Commit ac984b7 included the two .assets symlinks as the installer had re-pointed them on our PC.
The assets themselves were never changed; this puts the links back to main's values for the submission.

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>")
git update-ref refs/heads/team-submit "$COMMIT"
echo "team-submit -> $(git rev-parse --short team-submit) (parent team-exp $(git rev-parse --short "$BASE"))"
git diff --stat "$MAIN" team-submit -- .assets | tail -1
git diff --stat team-exp team-submit | tail -3
