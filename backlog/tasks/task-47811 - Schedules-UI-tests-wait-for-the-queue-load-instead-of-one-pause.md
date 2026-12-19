---
id: TASK-47811
title: Schedules UI tests wait for the queue load instead of one pause
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 04:05'
updated_date: '2026-12-19 04:57'
labels:
  - tests
  - flake
  - schedules
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_schedules_transfer_actions.py::test_key_bound_edit_refuses_on_a_transferring_row` failed in merge-queue CI (#4126): both key-bound verbs answered "select a task first" because the queue table had no rows yet. `test_committing_edit_on_a_server_owned_row_persists_under_its_own_owner` flakes the same way (`row_count 0 == 1`).

The Schedules workbench loads its queue on a worker after it mounts. Many Schedules UI tests push the workbench, wait one `pilot.pause()`, and then read the table or select a row. That holds on an idle machine only; on a loaded runner the rows have not arrived. The failure is older than #4126 and is a test race, not a product regression. The tests should wait for the load itself, so a loaded CI runner cannot fail them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One shared helper waits for the workbench's queue load to finish with the expected row count, on state rather than a fixed pause, within a generous liveness bound
- [x] #2 Row-selection helpers wait until the workbench has followed the cursor to the expected row before the test acts
- [x] #3 Every Schedules UI test that pushes the workbench and then reads or selects queue rows after a single pause waits through the shared helper; no assertion is removed or loosened and no product code changes
- [x] #4 Under load at `-n 4`, the two known flakes fail on the base and pass at least 60 of 60 copies each on the fix
- [x] #5 Every converted test file passes whole at `-n 4` three times, apart from failures shown to be identical on the base
- [x] #6 Settling the workbench treats a queue load cancelled by a newer refresh as finished work instead of failing, still waits for the refresh that replaced it, and still fails when a worker errors
<!-- AC:END -->

## Implementation Plan

1. Reproduce both flakes under load at `-n 4` on dev b030ecf5cb and record the table state at failure.
2. Read how `SchedulesWorkbench` loads the queue (`_request_tasks_refresh` worker group, `load_tasks`, `_render_table`, the `RowHighlighted` handler) and pick the real completion signal.
3. Add `wait_for_schedules_queue` and `select_schedules_row` to `Tests/UI/schedules_test_helpers.py`.
4. Sweep every `push_screen` in `Tests/UI/test_schedule*.py` with a script; convert each site whose next queue read follows a single pause, and route the file-local row-select helpers through the shared one.
5. A/B the two named tests under the same load on base and head; run every converted file whole three times; census, ruff, ruff gate, preflight.
6. (Added after the first whole-file runs.) `settle_schedules_workbench` and the keyboard-map tests' `wait_for_complete()` raised `WorkerCancelled` when a queue refresh superseded a load, on dev too. Fix that in the shared settle helper and route the keyboard-map waits through it.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `SchedulesWorkbench.on_mount` runs `load_tasks` on the exclusive `schedules-load-tasks` worker group. The rows reach the table only at the end of that worker, after `asyncio.to_thread` hops. Tests that pushed the workbench, waited one `pilot.pause()` and then read the table found 0 rows under load. On dev b030ecf5cb at `-n 4` with eight CPU burners, `test_key_bound_edit_refuses_on_a_transferring_row` failed 7 of 60 copies. Every failure read `['Nothing to edit — select a task first.', 'Nothing to enable or disable — select a task first.']`. `test_committing_edit_on_a_server_owned_row_persists_under_its_own_owner` failed 5 of 60 with `assert 0 == 1` (row_count).

**Helpers** (`Tests/UI/schedules_test_helpers.py`):
- `wait_for_schedules_queue(pilot, rows)` polls with `asyncio.sleep`, not `pilot.pause()` (TASK-36530's GIL lesson). It returns once no `schedules-load-tasks` worker of the screen is pending or running and the table holds `rows` rows, then pauses once and returns the table. "No load worker left" covers a failed load as well, so the first-load failure tests use it with `rows=0`. The liveness bound is 30 s.
- `select_schedules_row(pilot, index, workbench=None)` asserts that the row exists, then sets the cursor. It waits until `cursor_row` is that index and the screen's `RowHighlighted` handler has recorded that row's `_selected_row_id`.
- `settle_schedules_workbench` drains worker by worker through `_drain_workers`. It skips cancelled workers and waits again when a worker it waits on is cancelled, because a newer refresh replaced it. `WorkerFailed` still propagates (the Console agent rail lesson). Before this change, `wait_for_complete()` re-raised the exclusive group's supersede as `WorkerCancelled`.

**Sites.** A script swept every `push_screen` in `Tests/UI/test_schedule*.py`. It flagged each site whose first queue read (table, cursor, `_tasks`/`_visible_rows`, detail/inspector/empty state, row actions) came before any real wait. 36 sites were converted:
- `test_schedules_workbench.py`: 25;
- `test_schedules_keyboard_map.py`: 4;
- `test_schedules_transfer_actions.py`: 3;
- `test_schedules_notification_observer.py`: 3;
- `test_schedules_automations_tab.py`: 1 (`test_run_now_on_queue_tab_routes_a_definition_row_to_its_owner`).

These row-select helpers now go through `select_schedules_row`:
- `_select_row` in keyboard_map, transfer_actions and responsive_floor (responsive_floor's keeps its focus call);
- automations_tab's `_select_queue_definition`;
- reminder_edit_identity's `select_reminder`, which reminder_form_saves also uses.

The keyboard-map pause/`wait_for_complete`/pause triplets now call `settle_schedules_workbench`. The r-key refusal waits for its mark-read worker through settle instead of one pause.

Sites the sweep flagged that were left as they are, because none reads the queue load:
- two tests with no scheduling service: the m-key "nothing selected" test, and `test_no_task_selected_shows_friendly_copy`;
- eleven `test_schedules_results_tab.py` sites. The results view fills from its initial data at push, and the badge is a synchronous read in `on_mount`;
- the conflicts overlay, follow-in-Console, the timer spies, the next-run cover screen, and the automation edit-save toast.

No assertion was removed, and no product code changed.

**Evidence** (all through `_burndown/run.sh`, `-n 4`):
- The two named tests ran 60 copies each per round, base and head alternating under eight 15-minute CPU burners (load 24-37), over two rounds.
  - Base: 7 of 120 and 34 of 120 failed.
  - Head: 120 of 120 and 120 of 120 passed.
  - The whole transfer-actions file ×60 at load ~48 on head: the key-bound test passed 60 of 60.
- Six settle-prone tests ran 30 copies each at load 42-43: three keyboard-map definition-row tests, and three connected-workbench tests that use `_mount_connected_workbench` or settle.
  - Base: 41 of 180 failed, 18 of them `WorkerCancelled`.
  - Head: 180 of 180 passed.
- The converted files ran whole three times on the final head. `test_schedules_keyboard_map.py`, `test_schedules_automations_tab.py` and `test_schedules_responsive_floor.py` ran under a throwaway plugin that marks every item `bootstrap_profile`, because of the local `RecoveryRequired` trap. The two private-profile files ran plain.
  - Head: each run 296 passed and 19 passed. The same 2 failed each time; both are deterministic dev reds (below).
  - Base, same runs: 8, 9 and 6 failed.

Other users of the helper module ran once each on head and base at `-n 4`, with the same failing nodes on both:
- `test_schedules_unified_list.py`: 2 dev reds, `test_results_pull_reveals_the_rail_mark_all_read_button` (`_PullService` has no `sync_target_owner_id`) and `test_returning_to_the_screen_while_stale_refetches_definitions`;
- `test_schedules_results_tab.py`, under the bootstrap plugin: the same results-view-not-pushed family, 8 failed on head and 10 on base. This file calls neither new helper nor settle.

**Not fixed (dev reds, identical on base in every run).**
- `test_transfer_confirm_dialog_renders_brackets_literally` is a product bug. `SchedulesWorkbench._transfer_confirm_dialog` still applies `escape_markup` to the name and the warnings, but `ConfirmationDialog` now renders its message with `markup=False`. The dialog therefore shows `Move "Nightly \[PR-6] digest"`, with a literal backslash (`Content.plain` probe at base).
- `test_the_docked_task_detail_pane_scrolls_to_reveal_history_past_the_fold` fails its own precondition: "History is already visible before scrolling -- this size no longer reproduces the fold".

**Files.** `Tests/UI/schedules_test_helpers.py` and seven `Tests/UI/test_schedules_*.py` files.
<!-- SECTION:NOTES:END -->
