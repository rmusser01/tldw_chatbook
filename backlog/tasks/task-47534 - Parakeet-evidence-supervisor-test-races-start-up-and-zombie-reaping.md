---
id: TASK-47534
title: Parakeet evidence supervisor test races start-up and zombie reaping
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 13:40'
updated_date: '2026-12-17 15:30'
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
- [x] #4 On macOS, a native group of zombies that refuses signals does not make the supervisor raise; it still writes its result and stops the worker
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both candidate causes outside the suite.
2. Product: wait for the native group within `cleanup_seconds` when deciding `native_dead`.
3. Tests: a start-up readiness gate and a bounded wait in the new-session test; deterministic pins for the reaping delay and the zombie EPERM.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The zombie cause fits the logged assertion (`assert not True` from `_posix_group_exists(4451)`).

- **Zombie reaping.** A killed descendant stays a zombie in its group while its parent lives.
  - On Linux, `killpg(pgid, sig)` succeeds on a zombie. On macOS it raises `EPERM` for signal 0, SIGTERM and SIGKILL alike, and the probe counts `EPERM` as alive.
  - So the group outlives the kill until the parent dies and init reaps it.
  - A probe confirmed this on macOS and Linux (python:3.12-slim, `--network none`), 3/3 each: the group still existed 0.5 s after SIGKILL with its parent alive, and was gone once the parent was reaped.
  - The supervisor's `native_dead` check and the test both read the group once, right after killing the parent, so on a loaded runner both race init.
- **Start-up lag.** The supervisor reads the descendant's identity once, about 0.4 s after start. Two interpreter start-ups can take longer than that on a loaded runner.
  - This fits the logged failure only if the grandchild's write lands in the few-ms gap between the supervisor's read and the test's. Otherwise the test fails earlier, with `FileNotFoundError`.
  - It also leaves an untargeted `sleep(30)` grandchild behind. Fixed anyway.

**Changes**
- `.github/scripts/task598_external_parakeet_evidence.py`:
  - `native_dead` now waits with `_wait_for_posix_group(native_group, cleanup_seconds)`.
  - `_terminate_native_group` treats `PermissionError` from `killpg` as a zombie-only group and goes on to the wait. Review round 1 found that, on macOS, a hung worker with a dead native made `supervise` raise out of the timeout handler: no result JSON was written and the worker was left alive. Behaviour is otherwise unchanged: SIGTERM, wait, SIGKILL, wait.
- Tests:
  - A test helper, `_start_timeout_when`, wraps `Popen.communicate` so that the supervisor's timeout starts only once the child has set itself up, bounded at 10 s.
    - The new-session test waits for the grandchild's identity. It keeps the 0.2 s timeout and asserts with a bounded `_wait_for_posix_group(group, 5.0)`. An unkilled grandchild sleeps 30 s, so the test still fails if the supervisor never kills it.
    - The forced-timeout test waits for the populated tree, so its child has ignored SIGTERM before the timeout. The SIGKILL escalation and the removal of a live tree are now what it exercises.
  - `test_supervisor_waits_for_a_killed_native_group_to_be_reaped`:
    - A new-session process started beforehand and reaped by a thread stands in for the native group; its identity is written before supervise starts.
    - `_posix_group_exists` reports that group alive for 3 reads after the parent is terminated.
    - Red on dev's probe: `assert 'cleanup_failed' == 'timeout'`.
  - `test_supervisor_waits_out_a_zombie_group_that_refuses_signals`:
    - The native is killed and left unreaped, so it is a zombie. `os.killpg` raises `PermissionError` for SIGTERM and SIGKILL on that group, as macOS does.
    - The patched `_terminate` reaps the native once the worker is gone.
    - Red with the old `_terminate_native_group`: `PermissionError` out of `supervise`.

**Review round 2** (same reviewer, head f1bdf2af6b): no Important findings.
- Minor: two tests left their SIGTERM-ignoring child running when the supervisor failed to stop its worker. `_start_timeout_when` now returns the supervised processes, and `_stop_supervised` kills any still running in each test's `finally`. The new-session `finally` also tolerates `PermissionError`, which macOS raises on a zombie of a live parent.
- Nit: the zombie pin's worker now ignores SIGTERM, a hung worker, and the pin asserts that the supervisor stopped it (AC #4).
- Nit: plan step 3 updated.
- Mutation with `_terminate` skipped: three tests fail (new-session; the zombie pin with `[False] == [True]`; forced-timeout with `cleanup_failed`). No `sleep(30)` process is left afterwards.

**Checks**
- Mutations, each restored afterwards:
  - Native kill skipped: the new-session test and the reaping pin fail.
  - `_terminate` skipped: the forced-timeout test fails with `cleanup_failed`.
- Whole file: 54 passed in 3.2 s (it took about 7 s before the gate).
- No `sleep(30)` process left after any green run.
- Five repeat runs of the six supervisor tests: all passed, about 2.8 s each.
- `Tests/CI` at `-n 4`, CI-like: 2471 passed, 2 skipped.
- `ruff_gate.py`: rc 0. ruff F: clean. `ruff format`: clean. The three I001 findings in these files predate this change; they also fire on dev's copies.
- preflight: passed.
<!-- SECTION:NOTES:END -->
