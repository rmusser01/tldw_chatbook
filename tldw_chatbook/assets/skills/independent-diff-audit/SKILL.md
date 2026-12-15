---
name: independent-diff-audit
description: Audit a diff read-only for escape hatches, suppressed checks, boundary bugs, and missing test evidence.
argument_hint: "[diff range or file paths]"
user_invocable: true
disable_model_invocation: false
allowed_tools: [fs_read, fs_list, fs_glob, fs_grep, git_status, git_diff, git_log, git_blame, git_branches]
---

# Independent Diff Audit

Use this playbook to perform an independent, strictly read-only audit of local
changes, a commit range, or specific files.

## Audit Target

{{args}}

If the target above is empty, audit the current uncommitted workspace changes
(`git_status` and `git_diff`) or the scope established in the conversation.

## Read-Only Contract

- Use only read-only inspection tools (`fs_read`, `fs_list`, `fs_glob`,
  `fs_grep`, `git_status`, `git_diff`, `git_log`, `git_blame`, `git_branches`).
- Do **not** edit workspace files, run mutating commands, stage or commit
  changes, or request wider permissions.
- Report findings cleanly so the caller can decide what to change.

## Audit Workflow

1. **Inspect scope and full diff**
   - Run `git_status` and `git_diff` (plus `git_log` when auditing commits) to
     establish every modified, added, or deleted file.

2. **Read surrounding context, never hunks in isolation**
   - Use `fs_read` and `fs_grep` to read full modified functions, callers,
     callees, configuration surfaces, and matching test files.
   - Verify changed assumptions against every call site and data boundary.

3. **Audit high-risk failure modes**
   - **Escape hatches & suppressed checks:** new `# noqa`, `# type: ignore`,
     blanket `except Exception`, silenced errors, skipped/xfailed/weakened
     tests, or loosened lint/coverage/import ratchets.
   - **Logic, boundary & resource bugs:** off-by-one errors, None/empty inputs,
     encoding or path edge cases, leaked handles/locks, stale state, or broken
     identity/equality invariants.
   - **Permission & security boundaries:** unintended scope widening, unvalidated
     paths/inputs, or bypassed approval/trust checks.
   - **Test evidence gaps:** behavioral claims or error paths that lack real,
     meaningful tests or only assert mocked trivialities.

## Required Report

1. **Findings** ranked by severity (**Critical**, **Important**, **Minor**).
   For each finding include:
   - Exact `file:line` reference.
   - Concrete failure scenario or broken invariant.
   - Minimal fix direction.
2. **If no blocking findings exist:** explicitly list the inspected files and
   diff scope, plus any remaining blind spots (e.g. runtime tests not executed
   under read-only mode).
