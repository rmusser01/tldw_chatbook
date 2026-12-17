---
id: TASK-47534
title: Parakeet evidence supervisor test races start-up and zombie reaping
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 13:40'
updated_date: '2026-12-17 14:05'
labels:
  - ci
  - flake
dependencies: []
priority: medium
references:
  - .github/scripts/task598_external_parakeet_evidence.py
  - Tests/CI/test_task598_external_parakeet_evidence.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/CI/test_task598_external_parakeet_evidence.py::test_supervisor_terminates_a_descendant_in_a_new_session` failed in the required dev smoke job on #4258 (run 50050511058, 2026-12-17) with `assert not _posix_group_exists(...)`, on a branch that does not touch the probe or the test. The required check fails on a test that tells nothing about the change under review. The probe's own cleanup check has the same race: it can report `cleanup_failed` for a native group it did kill.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The supervisor treats a killed native group as gone once it has been reaped, waiting within its cleanup bound, instead of reading the group once
- [x] #2 A test that fails before the change pins that a reaping delay after the parent dies no longer turns a timeout into `cleanup_failed`
- [x] #3 The new-session test no longer depends on interpreter start-up finishing within 0.4 s or on init reaping before its assertion, and still fails if the descendant is never killed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both candidate causes outside the suite.
2. Product: wait for the native group within `cleanup_seconds` when deciding `native_dead`.
3. Tests: start-up headroom and a bounded wait in the new-session test; a deterministic pin for the reaping delay.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two causes fit the CI failure; the log cannot tell them apart, so both are fixed.

- **Start-up lag.** The supervisor reads the descendant's identity once: after the 0.2 s timeout and the 0.2 s wait for a parent that ignores SIGTERM. The parent and the grandchild are two Python start-ups, and on a loaded runner they can take longer than 0.4 s. In that case the grandchild is never targeted, `failure_code` is still `timeout`, and the test's assertion sees a live group. Reproduced with a script that delays the grandchild's identity write: at 0.6 s delay and 0.2 s timeout, the group was alive after supervise; at a 3.0 s timeout, it was gone.
- **Zombie reaping.** A killed descendant stays a zombie in its group while its parent lives. `killpg(pgid, 0)` succeeds on Linux, and on macOS it raises `EPERM`, which the probe counts as alive. The group therefore outlives the kill until the parent dies and init reaps it. A probe confirmed this on macOS and Linux (python:3.12-slim, `--network none`): 3/3 each, the group still existed 0.5 s after SIGKILL with its parent alive, and was gone once the parent was reaped. The supervisor and the test both read the group once, right after killing the parent, so on a loaded runner both race init.

**Changes**
- `.github/scripts/task598_external_parakeet_evidence.py`: `native_dead` now uses `_wait_for_posix_group(native_group, cleanup_seconds)`.
- The new-session test uses `timeout_seconds=3.0` and asserts `_wait_for_posix_group(group, 5.0)`. An unkilled grandchild sleeps 30 s, so the bound still fails if the supervisor never kills it.
- New `test_supervisor_waits_for_a_killed_native_group_to_be_reaped`:
  - A pre-started new-session process, reaped by a thread, stands in for the native group, and its identity is written before supervise starts.
  - `_posix_group_exists` reports that group alive for 3 reads after the parent is terminated, which models the reaping delay.
  - Red on dev's probe: `assert 'cleanup_failed' == 'timeout'`. Green after.

**Checks**
- Whole file: 53 passed.
- The two supervisor tests, 5 serial runs: all passed (about 4.5 s each).
- `Tests/CI` at `-n 4`, CI-like: 2470 passed, 2 skipped.
- `ruff_gate.py`: rc 0. `ruff check --select F`: clean. The three I001 findings in these files also fire on dev's copies; they are left alone.
- preflight: passed.
<!-- SECTION:NOTES:END -->
