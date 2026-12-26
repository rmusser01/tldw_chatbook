---
id: TASK-49052
title: Make backup test child processes import this checkout's core package
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 16:50'
labels:
  - tests
  - backup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six tests in `Tests/Backup_Recovery/test_canvas_policy_worker.py` fail in any checkout whose virtual environment resolves `tldw_profile_core` to a copy elsewhere. That includes every worktree that borrows the main checkout's environment. Their child process imports that other copy, and the tests' own guard refuses that. CI passes, because it installs from the checkout it tests. The failures look like regressions of whatever branch is being checked, and the other tests that share the runner silently test the wrong copy of the package.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The six tests pass in a worktree that borrows another checkout's virtual environment
- [x] #2 The import guard is unchanged
- [x] #3 Runs against an installed package still import the installed copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the child's error and confirm the cause by putting this checkout's core package on the path by hand.
2. Set that path in the shared child runner, before the installed-package branch replaces it.
3. Run the six tests and other users of the runner.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The child process failed on the tests' own guard with `AssertionError: tldw_profile_core`. The main checkout's virtual environment, which worktrees borrow, holds its own installed copy of the core package. Nothing told the child to prefer the copy in the checkout.

- `_run_child` in `Tests/Backup_Recovery/test_home_citation_retirement.py` now puts this checkout's `packages/tldw_profile_core/src` first on `PYTHONPATH`. Every test that uses the runner gets it. Processes that the product then starts with its own environment (a restart, a profile launch, the `-I` helpers) are not covered.
- The branch for an installed package still replaces `PYTHONPATH` as a whole, so those runs import the installed copy as before.
- The guard in `test_canvas_policy_worker.py` is unchanged. No product code changed.

Checked in a borrowed-environment worktree: the six tests failed before the change and passed after it, and 47 tests in `test_home_citation_retirement.py`, `test_canvas_policy_maintenance.py` and `test_restart_observation.py` passed with it.
<!-- SECTION:NOTES:END -->
