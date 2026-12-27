---
id: TASK-49470
title: Repair out-of-date scheduling tests
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 01:50'
labels:
  - tests
  - scheduling
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
34 scheduling tests fail every time on `dev`. They were found while verifying TASK-49037 (PR 4460). A PR that changes one of these files gets a red required check for a reason it did not cause, and the tests protect nothing while they fail. For each one it must first be settled whether the test is out of date or the app is wrong.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of each listed failure is recorded, and each is shown to be the test and not the app
- [x] #2 `test_schedules_marks_legend.py`, `test_schedules_new_button.py`, `test_schedules_sync_surface.py` and `test_schedules_disabled_state.py` pass
- [x] #3 `test_scheduler_heartbeat.py` and `test_task_run_ledger.py` pass without listing the scheduler loop's private state by hand
- [x] #4 The two listed tests in `test_schedules_unified_list.py` and the static content test in `test_schedules_workbench.py` pass
- [x] #5 No assertion is weakened, and the staleness tests fail when the behaviour they guard is removed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failures on `dev` and trace each to its cause.
2. Repair the test, or report it if the app is wrong.
3. Break the guarded behaviour temporarily to show the repaired tests notice.
4. Run the affected files alone and on top of PR 4460, which adds the profile mark to two of them.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 34 tests were out of date; the app is right in every case. Only files under `Tests/` changed.

| Tests | Cause | Repair |
|---|---|---|
| `test_schedules_marks_legend.py` (10), `test_schedules_new_button.py` (4), `test_schedules_sync_surface.py` (6), `test_schedules_disabled_state.py` (3) | The mounted footer reads the config. The per-test profile moves the config the app chose at collection, so the read is refused with `raw_source_selection_changed` | `bootstrap_profile` mark, as the neighbouring files have |
| `test_scheduler_heartbeat.py` (6), `test_task_run_ledger.py` (2) | They built `SchedulerLoop` with `__new__` and listed its private state by hand. TASK-32628 added `_maintenance_tasks` | Use the real constructor, so new state cannot be missing |
| `test_results_pull_reveals_the_rail_mark_all_read_button` | TASK-32892 made the pull ask the service for `sync_target_owner_id`; the stub had none | PR 4460 merged first with a copy in this one file; it is moved to the shared stub, with the real answer for "no server connected" |
| `test_returning_to_the_screen_while_stale_refetches_definitions` | `_push_conflicts_overlay` became a coroutine in `508127a6bb`; the test never awaited it, so no overlay opened | Await it (also in PR 4460) |
| `test_static_content_gate_skips_equal_copy_but_updates_changed_copy` | The update now passes `layout=True` (TASK-45709) | Expect that argument |

Also repaired, because the same causes made them unreliable or empty:
- `test_returning_to_the_screen_when_nothing_is_stale_refetches_nothing` had the same missing `await` and passed without opening anything. PR 4460 added the `await`; the test now also checks that the overlay opened.
- The new-button tests judged each screen after one idle turn. With the mark added, one still failed at a load average of about 190. They now wait for the state itself and check that the click landed. With a one-second delay injected into the chooser's close, the old versions of both chooser-choice tests fail and the new ones pass.
- `test_emergency_stop_offload_failure_holds_dispatch` now also checks that the heartbeat records the hold, because a refused tick would have satisfied it too.

Evidence (2026-12-25, macOS, `dev` at `03ada2ae09`):
- With the refetch removed, the "stale" test fails; with an unconditional refetch, the "nothing is stale" test fails.
- PR 4460, which adds the mark `test_schedules_unified_list.py` needs, merged on 2026-12-27. Before it merged, every listed file passed on this branch, or on top of that PR for this one file. Results after the rebase are in PR 4472.
- The other files that use the shared stub pass.

Not repaired here: under load, up to 4 tests of `test_schedules_workbench.py` that this change does not touch fail because they judge the screen after one idle turn. All 4 pass on `dev` and on this branch when run by themselves; `test_conflict_resolution_buttons_click_target_is_already_3_rows` also failed on PR 4460 without this change.
<!-- SECTION:NOTES:END -->
