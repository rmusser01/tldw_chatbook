---
id: TASK-46192
title: UI Fast Lane hybrid streams hit their deadline and a prompt-queue teardown flakes
status: To Do
assignee: []
created_date: '2026-12-12 17:07'
labels:
  - ci
  - ui
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three UI Fast Lane reds in two 2026-12-12 runs came from no test assertion:
- Nightly 48959954247 (dev 87e7233194), shard 2: stream 3 printed "368 passed, 3 skipped in 2231.78s", then "stream 3 timed out at its deadline; it was stopped with its process group". Every test passed; the stream outran its deadline.
- The same nightly, shard 5: stream 2 printed `Tests/UI/test_scoped_collapsible_select_rules.py .F.` and was then stopped at its deadline. The failure's message was never printed, so its cause is unknown. All 5 nodes of that file pass serially on macOS (31.6 s; `test_settings_providers_models_has_no_leaked_geometry` alone takes 17 s).
- #4152's run 48950956301, shard 12: `Tests/UI/test_console_prompt_queue.py::test_shelf_pause_after_shelf_resume_lets_the_queued_turn_finish` errored in teardown with `sqlite3.OperationalError: no such table: console_trace_maintenance_state` and "Native app workers remain uncertain; config retirement refused". The change under test did not touch Console.

A stream killed at its deadline hides any failure it was about to print, and a teardown error turns an unrelated PR red.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each hybrid stream finishes within its deadline on the current UI census, or the deadline is set from measured stream durations
- [ ] #2 A stream stopped at its deadline still reports the failures it has already seen
- [ ] #3 The scoped collapsible/select failure is reproduced with its message and fixed, or shown to be a timeout artefact
- [ ] #4 The prompt-queue shelf teardown no longer reads a missing trace-maintenance table, or the race is named and fixed
<!-- AC:END -->
