---
id: TASK-48417
title: Let the backup round-trip tests run while they make progress
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
priority: medium
references:
- Tests/Backup_Recovery/test_temporary_media_capture.py
- Tests/Backup_Recovery/test_workflow_recovery_schema.py
- Tests/Backup_Recovery/test_eval_retained_definitions.py
- Tests/Backup_Recovery/test_profile_pet_roundtrip.py
- Tests/Backup_Recovery/test_first_run_restore.py
- Tests/Backup_Recovery/test_portrait_performance_restore.py
- Tests/ProductionApp/test_backup_restore_end_to_end.py
- Tests/Backup_Recovery/restart_observation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several backup round-trip tests fail with `cancelled` or a timeout on a busy machine. They cancel their own capture after a fixed 30 or 50 seconds, start a second process with a fixed limit of 45 seconds, or wait 65 to 90 seconds for a whole backup or restore. The limits are shorter than the work takes at a load of 30 and more, so the tests report the speed of the machine and not a defect. TASK-41116 and TASK-41117 solved this for other tests of the same suite. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The listed tests pass on a loaded machine without any assertion being removed
- [x] #2 A child process that hangs still fails the test, by no CPU use or by an upper limit
- [x] #3 The restored-profile child process is started in one place instead of four copies
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure how far each child gets before it is cancelled
2. Give the captures a limit that fits inside the limit of their child process
3. Replace the fixed 45 s limits with the existing CPU-idle wait
4. Rerun the tests under load
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The tests now fail on a hang and not on a slow machine.

**Change.** The numbers are those of TASK-41116: a capture cancels itself after 540 s, and its process is stopped after 60 to 150 s without CPU use or at 600 s. The restore steps between the captures have the same limits; with the default of 180 s they failed twice at load 115 to 130.
- `test_temporary_media_capture.py` (was 30 s) and `test_profile_pet_roundtrip.py` (was 50 s) use these limits. So does the fresh capture in `test_inventory_unused_owners.py`, which cancelled itself after 225 s once at load 100 to 157.
- `_run_restored` in `test_temporary_media_capture.py` starts a fresh process on a restored home and waits with `_wait_while_busy`. It replaces four copies of a `subprocess.run(..., timeout=45)` block, in that file, in `test_workflow_recovery_schema.py` and in `test_eval_retained_definitions.py`.
- `test_first_run_restore.py` waits 540 s for the whole restore (was 90 s).
- The terminal journey in `test_backup_restore_end_to_end.py`, which `test_portrait_performance_restore.py` also drives, waits 540 s for a backup or restore (was 65 s) and 240 s for the restored app (was 45 s). The limit for the whole journey is 1500 s (was 180 s). Its waits for a screen are 60 or 120 s (was 20 or 30 s).
- Several such steps, and the wheel build of `native_package`, add up to more than pytest's 300 s per test. These tests now carry a marker of 900 to 3000 s, like others of the suite; that also holds for the files of TASK-48418.

A first version with 180 s and 240 s was not enough: the workflow test ran into the 240 s at load 155.

`test_eval_retained_definitions.py` was not on the list of failures. It runs the same capture script with the same fixed limit, so it changed with the others.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. On dev all eight listed tests fail. Here they pass: the four of `test_temporary_media_capture.py` (300-807 s each), the workflow history (548 s), the profile pets (883 s), the portrait frames (824 s) and the first-run restore (815 s, with TASK-48416). `test_eval_retained_definitions.py::test_complete_rebackup_retains_eval_after_source_and_candidate_removal` passes too, and it passes on Linux, macOS and Windows in the Eval recovery jobs. Linux, CI run 51430108957: the whole of `test_temporary_media_capture.py` (35) and `test_workflow_recovery_schema.py` (27) pass, and so do the first-run restore and the portrait frames.
<!-- SECTION:NOTES:END -->
