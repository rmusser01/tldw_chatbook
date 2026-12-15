---
name: reproduce-first-bugfix
description: Reproduce a bug with observed failure output before editing, isolate root cause, and prove the fix green.
argument_hint: "[bug report or failing command]"
user_invocable: true
disable_model_invocation: false
---

# Reproduce-First Bugfix

Use this playbook to diagnose and fix a bug with verified evidence. Never edit
production code until the failure has been reproduced and understood.

## Bug Report / Target

{{args}}

If the target above is empty, use the surrounding conversation to identify the
bug report or failing command; ask for clarification if none is established.

## Permissions & Boundaries

- Operate strictly within active session permissions and workspace bindings.
- Never bypass approval prompts, disable safety checks, or run unapproved
  destructive commands.
- If a reproduction or verification command is blocked by permissions or the
  environment, state the exact blocker and stop instead of guessing a fix.

## Workflow

1. **Reproduce before editing (Red)**
   - Run the smallest command or test that triggers the reported failure.
   - Record the exact command, non-zero exit code, and observed failure output.
   - If the bug does not reproduce, gather missing inputs or state clearly why
     it cannot be reproduced in this environment; do not apply speculative edits.

2. **Isolate the root cause**
   - Inspect the exact failing code path, its callers, and its invariants using
     read-only inspection (`fs_read`, `fs_grep`, `git_diff`, `git_log`).
   - Trace the defect to its source rather than patching a downstream symptom.
   - Avoid scatter-shot or unverified edits across unrelated files.

3. **Capture a failing regression test**
   - Add or narrow a targeted test that fails for the exact same root cause.
   - Run the test and confirm it fails before changing production code.

4. **Apply the minimal root-cause fix**
   - Fix the underlying defect with the smallest clean change that preserves
     existing contracts.
   - Never mask failures with blanket `except Exception`, silent fallbacks,
     `# noqa`, `# type: ignore`, or weakened/skipped tests.

5. **Verify fresh after the final edit (Green)**
   - Re-run the regression test, the original reproduction command, and any
     relevant lint or targeted check after the last edit.
   - Check `git_status` and `git_diff` to confirm no stray edits remain.

## Required Report

Report two explicit sections:

- **Observed evidence:** exact commands run (red repro and fresh post-edit
  green checks), exit codes, and observed pass/fail counts.
- **Root cause & fix:** concise explanation of the defect, changed files, and
  any checks not run or blocked by permissions.
