#!/usr/bin/env bash
set -euo pipefail

MODE="merge"
AUTO_STASH=1

usage() {
  echo "Usage: $(basename "$0") [-m | -r] [--no-stash]"
  echo "-m   merge main into current branch (default)"
  echo "-r   rebase current branch onto main"
  echo "--no-stash do not stash local changes automatically"
  exit 0
}

for arg in "$@"; do
  case "$arg" in
    -h|--help) usage ;;
    -m) MODE="merge" ;;
    -r) MODE="rebase" ;;
    --no-stash) AUTO_STASH=0 ;;
    *) echo "Unknown option: $arg"; usage ;;
  esac
done

git --version >/dev/null

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$CURRENT_BRANCH" = "HEAD" ]; then
  echo "Detached HEAD. Checkout a branch first."
  exit 1
fi

REMOTE="origin"
if git ls-remote --heads origin main >/dev/null 2>&1; then
  REMOTE="origin"
elif git ls-remote --heads upstream main >/dev/null 2>&1; then
  REMOTE="upstream"
fi

git fetch "$REMOTE" main

if git show-ref --verify --quiet refs/heads/main; then
  :
else
  git checkout -b main "$REMOTE/main"
fi

git checkout main
git pull --ff-only "$REMOTE" main || true
git checkout "$CURRENT_BRANCH"

STASHED=0
if [ $AUTO_STASH -eq 1 ]; then
  if ! git diff --quiet || ! git diff --quiet --cached; then
    git stash push -u -m "sync_main_to_branch $(date +%s)"
    STASHED=1
  fi
fi

if [ "$CURRENT_BRANCH" = "main" ]; then
  echo "On main. Updated main. Nothing to sync."
else
  if [ "$MODE" = "merge" ]; then
    git merge --no-edit main || {
      echo "Merge conflict detected."
      echo "You are currently in the middle of a merge."
      echo "Fix conflicts and then commit the result."
      exit 1
    }
  else
    git rebase main || {
      echo "Rebase conflict detected."
      echo "Fix conflicts and then run 'git rebase --continue'."
      exit 1
    }
  fi
fi

if [ $STASHED -eq 1 ]; then
  if git stash list | head -n1 | grep -q "sync_main_to_branch"; then
    git stash pop -q || true
  fi
fi

echo "Synced main to branch: $CURRENT_BRANCH"

