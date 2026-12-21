---
name: verify-before-done
description: Verify finished work with fresh post-edit commands, diff hygiene checks, and observed output before claiming done.
argument_hint: "[scope or files changed]"
user_invocable: true
disable_model_invocation: false
---

# Verify Before Done

Use this playbook before reporting that a fix, feature, or refactor is complete.
Completion claims require fresh post-edit evidence, not assumptions or stale
output.

## Scope / Target

{{args}}

If the scope above is empty, verify the changes discussed in the surrounding
conversation and active workspace diff.

## Permissions & Boundaries

- Respect active session permissions, workspace scopes, and approval prompts.
- Respect one-way-door boundaries: never auto-push, force-reset, rewrite shared
  history, or run destructive commands without explicit user confirmation.
- Never claim a check passed if it was skipped, truncated, or blocked.

## Verification Checklist

1. **List every claim and its proof**
   - Enumerate each claim you intend to make (bug fixed, behavior added, tests
     passing, lint clean, docs updated).
   - Map every claim to the exact verification command that proves it.

2. **Run fresh checks after the final edit**
   - Execute the targeted test, lint, type, or build commands *after* the last
     file modification.
   - Discard any test or command output collected before the final edit; re-run
     if even a small follow-up change occurred.

3. **Audit diff hygiene**
   - Inspect `git_status` and `git_diff` (or `git status` / `git diff`).
   - Check for stray files, unintended debug prints, out-of-scope edits,
     weakened assertions, or newly added `# noqa` / `# type: ignore`
     suppressions.
   - Fix any hygiene issues and re-run verification before concluding.

4. **Check negative and boundary outcomes**
   - Confirm exit codes are `0` and check exact pass, fail, skip, and error
     counts.
   - Note any warnings, skipped tests, or environment caveats honestly.

## Required Report

Always separate verified facts from gaps:

- **Observed evidence:** exact commands run after the last edit, their exit
  codes, pass/fail/skip counts, and diff hygiene summary.
- **Not run / blocked:** every check that was not executed, skipped, or blocked
  by session permissions or environment limits, with the exact reason.
