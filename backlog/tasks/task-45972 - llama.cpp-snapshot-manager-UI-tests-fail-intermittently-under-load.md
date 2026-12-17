---
id: TASK-45972
title: llama.cpp snapshot manager UI tests fail intermittently under load
status: To Do
assignee: []
created_date: '2026-12-12 01:25'
labels:
  - testing
  - flaky
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - Tests/UI/test_llamacpp_snapshot_manager.py
  - tldw_chatbook/LLM_Management/snapshot_service.py
---

## Description

Found by TASK-45926 (2026-12-11, base dev 82280a724f, macOS, load average 21-33). `Tests/UI/test_llamacpp_snapshot_manager.py` failed every mounted test at setup with the config redirect (`raw_source_selection_changed`), on dev and in CI's dev smoke. TASK-45926 gave the file the bootstrap profile, and its tests now run for the first time in a long while.

Under load, a different few fail on each run:
- run 1 at -n 4: 2 failed;
- run 2 at -n 4: 6 failed;
- run 1 serial: 1 failed;
- run 2 serial: 3 failed.

Every node that failed in one run passed in another. The assertions involved:
- repaint and refresh counters (`assert 50 == 1`, `assert 16 == 13`, `assert 0 == 1`);
- a status copy that had not updated yet (`'Reload' in ...`);
- an operation still `preparing` where `outcome_unknown` was expected;
- one `SnapshotError: launch_unavailable` in the private-profile child of `test_paint_elapsed_repaints_only_when_the_status_copy_moves`. That child also failed before the marker, and passed in CI.

It has not been established whether these are test timing assumptions or product races.

## Acceptance Criteria
- [ ] Each intermittent failure is traced to its cause, a test timing assumption or a product race, with evidence
- [ ] The file passes repeated runs under load (several runs at -n 4 with other work running) with no intermittent failure, and no assertion is weakened
- [ ] The file runs on a pull-request lane, or the notes say why not

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Progress (2026-12-14, on TASK-45983's branch; this task stays open).** One intermittent failure is traced and fixed:
- **Cause:** `test_paint_elapsed_repaints_only_when_the_status_copy_moves` polled every 10 ms for the transient `awaiting_ack` after `start_save(0)` without first holding the fake server (`h.hold.clear()`). The save could pass `awaiting_ack` between two polls, and the 5 s timeout then fired. Its `finally` re-sets the hold, so holding was intended; its sibling `test_details_observation_is_absolute_and_elapsed_timer_does_not_refresh`, which polls for the same state, clears the hold first.
- **Evidence:** on 2026-12-14 it failed 2 of 2 full-file runs. An alternating single-node A/B passed 1 of 4 with TASK-45983's head widget and 1 of 4 with the round-1 widget (load 5-8), so the widget was not the cause. TASK-45983's round-2 reviewer could not reproduce it at load about 50 (4 of 4 passed before and after the fix), plausibly because a slower save stays in `awaiting_ack` for longer: they measured a 35 ms dwell. The hold is needed anyway, since without it the status can move on while the test drives `_paint_elapsed`.
- **Fix:** `h.hold.clear()` before `start_save(0)`. The node then passed 10 of 10 alone.

A second failure mode of the same node is not fixed: under load `start_save(0)` raises `SnapshotError: launch_unavailable` (1 of 2 at -n 4, load 44), as does `test_details_observation_is_absolute_and_elapsed_timer_does_not_refresh`. Lead, by reading: both call `start_save(0)` after `push_screen` and one `pause()`, but `_eligible` (snapshot_service.py:270-276) needs `generation.ready`, which only `_refresh_generation` sets (:229); `test_detach_does_not_cancel_submitted_save` awaits `h.service.refresh()` first (:265).

**Lead (2026-12-17, from TASK-47108's probe).** Opening Models refreshes the manager once, from the window's first llama.cpp view activation, which starts from a `call_after_refresh` after the window mounts (`_finish_deferred_mount` → `_initialize_view` → `_finish_view_activation`). A test that captures a call count (`before`) after a fixed `pause()` can therefore still have that refresh in flight, which would explain the call-count mismatches (`16 == 13`-style) and, through `generation.ready`, the `launch_unavailable` above. TASK-47108's test waits instead until no `snapshot-view-refresh` worker is left; the counting tests could do the same before capturing `before`.

Still open: the other intermittent failures this task names, including `launch_unavailable`, the repeated loaded runs at -n 4 (AC #2), and the lane (AC #3).
<!-- SECTION:NOTES:END -->
