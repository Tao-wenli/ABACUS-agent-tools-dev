---
name: "git-sync-branch"
description: "Synchronizes the current Git branch with the main branch via merge or rebase. Invoke when users need to update their feature branch with the latest changes from main."
---

# Git Sync Branch Skill

This skill automates the synchronization of the current Git working branch with the `main` branch, ensuring code is up-to-date with the latest upstream changes. It encapsulates the `sync_main_to_branch.sh` script logic.

## Capabilities

- **Automatic Remote Detection**: Smartly identifies whether `main` is on `origin` or `upstream`.
- **Flexible Sync Strategy**: Supports both **Merge** (default) and **Rebase** workflows.
- **Safety Mechanisms**:
  - Auto-stashes uncommitted changes before syncing.
  - Prevents operations on detached HEAD.
  - Restores stashed changes after sync.

## Usage

### 1. Standard Merge Sync (Recommended)
Updates the current branch by merging changes from `main`. Preserves branch history.

> **Pre-flight Check**: Ensure you are on the `abacus-develop` branch before running.
> **Protection Policy**: This workflow assumes local `toolbox/ABACUS/` files should take precedence over upstream changes.

```bash
# 1. Ensure correct branch
git checkout abacus-develop

# 2. Run sync script
bash scripts/sync_main_to_branch.sh -m

# 3. (If Conflicts Occur) Protect local ABACUS tools
# This command forces local versions for all files in toolbox/ABACUS/
git checkout --ours toolbox/ABACUS/
git add toolbox/ABACUS/
git commit -m "Merge main, preserving local ABACUS toolset"
```
*Equivalent to: `git fetch origin main && git merge origin/main`*

### 2. Rebase Sync
Replays current branch commits on top of `main`. Creates a linear history but rewrites commit hashes.

```bash
bash scripts/sync_main_to_branch.sh -r
```
*Equivalent to: `git fetch origin main && git rebase origin/main`*

### 3. Sync Without Stashing
If you prefer to handle local changes manually:

```bash
bash scripts/sync_main_to_branch.sh --no-stash
```

## Implementation Details

The underlying script performs the following steps:
1. **Validation**: Checks for Git installation and valid branch state.
2. **Remote Check**: Determines if `main` tracks `origin` or `upstream`.
3. **Fetch**: Updates local `main` reference from remote.
4. **Stash**: Saves working directory state (unless disabled).
5. **Sync**: Executes `merge` or `rebase`.
6. **Restore**: Pops stashed changes if they were auto-saved.

## Error Handling

- **Detached HEAD**: The skill will abort if not on a valid branch.
- **Merge Conflicts**: 
  - In **Merge Mode**: Git will pause and ask you to resolve conflicts.
  - In **Rebase Mode**: Git will pause at the conflicting commit.
  - **Resolution**: 
    1. Identify conflicted files: `git status`
    2. Keep local version (if maintaining independent toolset): `git checkout --ours <filename>`
    3. Keep upstream version: `git checkout --theirs <filename>`
    4. Complete merge: `git add . && git commit -m "Merge main"` (or `git rebase --continue`)
- **Network Issues**: If `git fetch` fails, the script exits safely without modifying local state.

## Best Practices

- **Frequent Syncs**: Run this skill daily to minimize merge conflicts.
- **Clean State**: Although auto-stash is supported, it's best to commit your work before syncing.
- **Rebase Caution**: Only use `-r` (rebase) on private feature branches that haven't been shared with others.

## References

- **Script Source**: [sync_main_to_branch.sh](scripts/sync_main_to_branch.sh)
