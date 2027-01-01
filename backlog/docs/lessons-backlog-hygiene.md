# Lessons: Backlog, Git, Worktree & Shell Hygiene

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-backlog-hygiene-archive.md](lessons-archive/lessons-backlog-hygiene-archive.md)

## Backlog Task IDs, ADRs & CLI Quirks

- **Sweep EVERY remote and branch before allocating a task ID or ADR number.** IDs collide constantly across concurrent branches and worktrees — sweep all remotes (`git fetch --all`), not just local `dev`, and re-verify at commit/merge time.
- **Before renumbering a duplicate ID on `dev`, check for a resurrected ghost.** Search for an already-renumbered twin before creating another rename.
- **Search the board and open PRs before investigating or filing a bug.** Claiming a task does not reserve it against an in-flight PR, and a reported defect may already be fixed or tracked.
- **Five-digit IDs and CLI flag traps:**
  - `backlog task <id>` and `backlog task edit <id>` can silently no-op on five-digit IDs — verify the target file actually changed on disk.
  - `backlog task create`: `-l` splits on commas, while `--ac` does **not** split on commas (and repeating `--ac` can collapse values). Inspect the generated Markdown file directly.
  - Never pass `-p <priority>` to `backlog task create`: `-p` is `--parent`, which corrupts the assigned ID; use `--priority`.
  - `backlog task edit --notes` **replaces** notes; use `--append-notes` to append.
- **Keep Backlog filenames cross-platform safe (TASK-21139).** Avoid characters illegal on Windows (`:`, `?`, `*`, `<`, `>`, `|`, quotes) or non-ASCII octal-escaped quirks in `git ls-tree`.
- **Do not write brittle line-delta ACs (TASK-36950.3).** A "shrink by N lines" criterion goes stale when an earlier PR moves code; frame ACs around verifiable outcomes and invariants.
- **Audit the actual board and task YAML syntax.** Validate findings against the raw YAML frontmatter (PR #2026) and check `scripts/check_backlog_task_files.py`.

## Git Worktrees, Stash, Rebase & Merge Discipline

- **NEVER use `git stash` in a multi-worktree or multi-agent repo.** `refs/stash` is repo-global, not worktree-isolated — stashing hands your changes to another session or pops someone else's work.
- **Never run parallel agents in the same worktree.** They share one Git index (`HEAD` and staging area). Give each concurrent task its own worktree, and verify `pwd` after deleting a worktree so Git does not silently operate on the parent checkout (TASK-31985).
- **Keep long-lived working ledgers outside disposable worktrees.** Gitignored files inside a worktree die when the worktree is removed.
- **Rebase and conflict safety:**
  - Never run `git add -A` while resolving a rebase conflict.
  - Rebase onto fresh `origin/dev` (not a stale local `dev`), and verify the live target branch separately from PR base metadata.
  - After restacking or rebasing, verify code hunks survived alongside task-file hunks (a bad restack can keep the task file and drop code) and re-check repository-wide manifests/censuses.
  - Never hand-merge `tldw_chatbook/css/tldw_cli_modular.tcss` — edit source modules and regenerate with `python tldw_chatbook/css/build_css.py`.
  - Be wary of `--autosquash` with a shared `rerere` cache: it can silently replay another session's conflict resolution (TASK-33910.4).
  - Never rewrite local commits with `git reset --soft origin/dev`: every worktree's fetch moves that ref. The next `git add` then commits the old text of each file that `dev` changed meanwhile and undoes merged work. TASK-56219 undid two task files of PR 4561 this way, and a "same content as before the rewrite" check still passed. Reset to `$(git merge-base HEAD origin/dev)`, then compare `git diff --cached --stat` with the files you meant to change before you commit. (`git diff origin/dev...HEAD` shows nothing at that point: `HEAD` is the merge base until the new commit.)
- **`dev` has strict branch protection (`enforce-admins`).** A BEHIND PR cannot merge even with `--admin`; verify base and head SHAs directly.
- **Read plan anchors from committed HEAD, not a dirty tree.** Uncommitted line numbers shift as soon as the working tree changes.
- **Check `git diff --check` for trailing whitespace / Markdown hard breaks.** Two trailing spaces can survive review and fail diff checks, or change rendering if stripped carelessly.

## Shell, Scripting & Search Gotchas (zsh / macOS / PowerShell)

- **`git grep -E` on macOS (BSD/POSIX ERE) does NOT support `\b` (TASK-33910.4).** A zero-hit ID sweep using `\b` is a regex failure, not a clearance — use `-w`, `[[:<:]]`/`[[:>:]]`, or `rg`.
- **zsh-specific landmines:**
  - Never assign lowercase `path=...` in zsh; `path` is tied to `$PATH` and wipes command lookup.
  - Brace variable expansions before colons: write `"${b}:path"`, not `"$b:path"` (zsh parses `:path` as a history modifier and silently rewrites the string).
  - zsh does **not** word-split unquoted `$var` by default; `rm -rf $S/$2` with empty `$2` evaluates to `rm -rf $S/` — always double-quote paths and guard empty variables (`"${dir:?}"`).
- **Never nest a heredoc inside `git commit -F - <<'EOF'`.** The inner delimiter terminates the commit message early.
- **Scripted `str.replace(old, new, 1)` matches only the first occurrence.** Assert uniqueness or verify the diff whenever batch-editing files by script.
- **PowerShell validation errors need terminating semantics (`-ErrorAction Stop` / `throw`, TASK-35644).** Non-terminating errors leave `$LASTEXITCODE` / pipeline execution moving past failures.
- **Background loops must hold an explicit lockfile.** Do not rely on `pkill -f` to find or deduplicate sibling background processes.
- **Verify QA artifacts are committed or captured before deleting scratch directories.**
