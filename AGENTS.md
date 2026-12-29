# Repository workflow

Keep one primary checkout and one long-lived branch, `main`. Use the existing
checkout for routine work. Follow any explicit request to work locally, use a
pull request, or leave work in progress.

## Before editing

- Check `git status --short --branch`, `git worktree list`, `git branch -vv`,
  and `git remote -v`. Preserve unrelated changes and other people's work.
- `origin` is `eren-ay/ai-toolkit`. Local `main` tracks `origin/main`.
  `upstream` is `ostris/ai-toolkit` and is for fetching only.
- Fetch `origin`. On a clean `main`, run `git merge --ff-only origin/main`.
  If histories diverge, inspect both sides and preserve their commits. Never
  reset or force-push to make the counts match.
- When checking for updates, fetch `upstream main` and review
  `git log --oneline main..upstream/main`. Integrate upstream changes when
  requested, preserving the fork's features. Keep unrelated updates and
  unmerged PRs out of feature work.

## Finish a change

1. Review the diff, run the relevant tests and build checks, and report any
   failures or skipped checks. Stage only the intended files. Check
   `git diff --cached --check` before committing. Keep secrets, datasets,
   checkpoints, local configuration and generated outputs out of Git.
2. If isolation is needed, use a temporary `codex/` branch and record which
   branch and worktree you created. Integrate completed, tested work into
   `main` from the primary checkout. Prefer a fast-forward when possible.
   For PR work, wait for the requested review and merge before cleanup.
3. For work authorized for publication, fetch `origin` again, verify the push
   destination, and push with `git push origin main`. If GitHub has advanced,
   integrate the new commits and retest before retrying. Never push to
   `upstream`.
4. Fetch `origin` and verify `git rev-list --left-right --count main...origin/main`
   returns `0 0`. Confirm the live SHA with `git ls-remote origin refs/heads/main`.
   For local-only work, report unpublished commits instead.

## Clean up completed work

- Only clean up temporary branches and worktrees created for the completed
  task. Never remove the primary checkout, `main`, another contributor's work,
  or a checkout with active processes, locks, local edits or needed files.
- Verify the temporary tip is included in `main` and, for published work,
  `origin/main` with `git merge-base --is-ancestor`. Inspect the worktree for
  untracked and ignored files before removal. If uncertain, keep it and report why.
- From the primary checkout, use `git worktree remove <path>` for a clean
  temporary checkout, then `git branch -d <branch>`. Never force removal.
  Delete a temporary remote branch only when authorized, its current tip
  is verified merged, and no open PR depends on it.
- Recheck status, branches and worktrees. Report the final commit, sync state,
  checks run and any remaining work. Leave the primary checkout on `main`.
