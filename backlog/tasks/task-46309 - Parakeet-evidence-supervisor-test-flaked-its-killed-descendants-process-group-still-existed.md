---
id: TASK-46309
title: "Parakeet evidence supervisor test flaked: its killed descendant's process group still existed"
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - ci
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/CI/test_task598_external_parakeet_evidence.py::test_supervisor_terminates_a_descendant_in_a_new_session` failed once in the required "Dev smoke and affected contracts" job: run 48900774350, attempt 1, 2026-12-12, PR #4119 head 46749b1c95. That was 1 failed and 2452 passed on 4 xdist workers, and attempt 2 passed. The failure was at line 247, `assert not evidence._posix_group_exists(identity["native_process_group_id"])`, reported as `assert not True`: the grandchild's process group was still there after `supervise` returned "timeout".

The test runs the supervisor with `timeout_seconds=0.2` and `cleanup_seconds=0.2` (line 234-241), then asserts immediately. Reading `.github/scripts/task598_external_parakeet_evidence.py` on origin/dev 87e7233194 gives two possible causes. The failing log does not show which:
- **The group was announced too late to be killed.** `supervise` reads the grandchild's group from the control file once, after the timeout and a 0.2 s wait for the parent (line 594-599, `_native_process_group` at line 524-535). Under load, two interpreter start-ups may not have written the file by then. The supervisor then kills nothing, and with no cleanup root the result is still "timeout" (line 607-621). If so, this is a supervisor gap, not only a test-timing one.
- **It was killed but not yet reaped.** `_terminate_native_group` (line 538-549) waits at most 0.2 s per signal, and `_posix_group_exists` (line 505-514, `killpg(group, 0)`) also reports a zombie as alive. TASK-42628 saw this shape fail 3 of 3 in a container whose PID 1 never reaps.

Earlier: TASK-34789 recorded one flake of this test, then 54 attempts with no failure once it moved to the required lane. Nothing open tracks it.

Source: CI failure on PR #4119 seen during the 2026-12-12 PR reviews.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Which cause it is, or both, is shown by a measurement under CPU load (for example the starved-CPU recipe) and recorded
- [ ] #2 If the supervisor can miss a descendant whose group is announced after its single read, the supervisor is fixed or reports cleanup failure, and a test pins that
- [ ] #3 The test passes repeatedly under the same load that reproduced the failure, with the count recorded
<!-- AC:END -->
