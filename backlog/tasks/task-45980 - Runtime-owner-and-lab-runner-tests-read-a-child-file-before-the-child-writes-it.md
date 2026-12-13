---
id: TASK-45980
title: Runtime-owner and lab-runner tests read a child's file before the child writes it
status: In Progress
assignee: []
created_date: '2026-12-12 06:57'
labels:
  - tests
  - flaky
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two tests wait for a child process to write a file. Each polls until the file exists, then reads it. `Path.write_text()` creates the file before it writes, so the parent can read it in between and get an empty string. `Tests/Plugins/test_runtime_owner.py::test_owner_death_after_spawn_before_publication_preserves_pending` failed this way on macOS in Managed plugin qualification run 48931399311 (`assert '' == 'stopped'`); the same job had passed on the previous head. `Tests/Chunking/test_lab_runner.py::wait_pid` has the same loop and would raise on `int('')`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The runtime-owner test waits for the child's content, not only the file's name.
- [ ] #2 `wait_pid` in `Tests/Chunking/test_lab_runner.py` waits for the pid, not only the file's name.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**AC #1.** The poll loop now waits until the file reads `stopped`, with the same 10-second deadline.

**Negative control.** A scratch script ran a writer that opens the file, flushes, waits 0.3 s, then writes `stopped`. The old loop read `''`; the new loop read `stopped`.

**Checks.** On dev 87e7233194, the PR's smoke selection (`Tests/Chat/test_console_approval_scope_journeys.py`, `Tests/MCP/test_approval_timeout_policy.py`, `Tests/Plugins/test_runtime_owner.py`, `Tests/test_smoke.py`) passed 66 with 1 skipped.

**AC #2 is left for later on purpose.** The two-line fix is ready, but Tests/Chunking fails 299 of 885 nodes on dev, 286 of them with `raw_source_selection_changed`. Any PR that edits `test_lab_runner.py` runs that file in its dev smoke, which would go red. TASK-45911 takes the directory to 2-3 failures without editing its files. Apply the `wait_pid` change once TASK-45911 is on dev.
<!-- SECTION:NOTES:END -->
