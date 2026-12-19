---
id: TASK-47811
title: Schedules UI tests wait for the queue load instead of one pause
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 04:05'
updated_date: '2026-12-19 06:10'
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

The light CI tier runs every test file a PR changes, whole, plus samples of their importers, one pytest process per file (TASK-42521). Any red node in those files fails this PR's required check. So the reds already present in them are in scope too: the Move dialog's double escape (a product bug), a fold test whose precondition no longer held, the profile trap in files that lack the `bootstrap_profile` marker, and two stale Lab harnesses.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One shared helper waits for the workbench's queue load to finish with the expected row count, on state rather than a fixed pause, within a generous liveness bound
- [x] #2 Row-selection helpers wait until the workbench has followed the cursor to the expected row before the test acts
- [x] #3 Every Schedules UI test that pushes the workbench and then reads or selects queue rows after a single pause waits through the shared helper; no assertion is removed or loosened
- [x] #4 Under load at `-n 4`, the two known flakes fail on the base and pass at least 60 of 60 copies each on the fix
- [x] #5 Every converted test file passes whole at `-n 4` three times, apart from failures shown to be identical on the base
- [x] #6 Settling the workbench treats a queue load cancelled by a newer refresh as finished work instead of failing, still waits for the refresh that replaced it, and still fails when a worker errors
- [x] #7 A name or warning holding `[` shows as typed, with no backslash, in every confirmation dialog that paints literally (the Schedules Move dialog, Evals' Delete bench, both portrait disclosures); every other caller of ConfirmationDialog and its subclasses has been checked
- [x] #8 The docked History fold test runs at a size where History really is below the fold, keeps its precondition, and passes
- [x] #9 Every test the light tier selects for this branch passes when run as run_light runs it: one process per file, serial, `--timeout=180`, TLDW_CONFIG_PATH unset
<!-- AC:END -->

## Implementation Plan

1. Reproduce both flakes under load at `-n 4` on dev b030ecf5cb and record the table state at failure.
2. Read how `SchedulesWorkbench` loads the queue (`_request_tasks_refresh` worker group, `load_tasks`, `_render_table`, the `RowHighlighted` handler) and pick the real completion signal.
3. Add `wait_for_schedules_queue` and `select_schedules_row` to `Tests/UI/schedules_test_helpers.py`.
4. Sweep every `push_screen` in `Tests/UI/test_schedule*.py` with a script; convert each site whose next queue read follows a single pause, and route the file-local row-select helpers through the shared one.
5. A/B the two named tests under the same load on base and head; run every converted file whole three times; census, ruff, ruff gate, preflight.
6. (Added after the first whole-file runs.) `settle_schedules_workbench` and the keyboard-map tests' `wait_for_complete()` raised `WorkerCancelled` when a queue refresh superseded a load, on dev too. Fix that in the shared settle helper and route the keyboard-map waits through it.
7. (Added in review round 2.) Drop the double escape at its root: AST-scan every ConfirmationDialog construction and subclass for an escape on the title or message, fix each caller, and pin each one with a test.
8. Re-measure the docked pane and pick a size with a real fold.
9. Compute the light plan with `tier_policy.select_changes`, run it file by file as run_light does, and fix every red: markers where the profile trap fires, stale harnesses at their root.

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

**Round 2: the files the light tier runs** (rebased onto dev 09b7580d57). The light tier runs every changed test file whole, plus samples of their importers, one process per file (TASK-42521). So every red node in those files had to go.

- **Confirmation dialogs escaped twice.** `ConfirmationDialog` paints its title and message with markup off (TASK-32802.2), but four callers still escaped `[`, so users saw a stray backslash:
  - the Schedules Move dialog (`_transfer_confirm_dialog`: the name and the server's warnings);
  - Evals' "Delete bench?";
  - the portrait component-generation disclosure;
  - the portrait speech-sample disclosure.

  An AST scan covered all 118 constructions of `ConfirmationDialog` and its ten subclasses, each of which also paints literally. It checked for an escape reaching a title or message directly, through a local name, or through a helper in any module, and found no other caller. The markup census does not cover dialog messages, so it is unchanged. Tests:
  - `test_transfer_confirm_dialog_renders_brackets_literally` was red on dev and is green now.
  - The Evals test used to pin the escaped message. It now asserts on the painted label, and waits for the worker that pushes the dialog instead of one pause.
  - Two new persona tests capture each disclosure.

  On dev all four fail with the backslash.
- **The docked History fold.** At (235, 52) one reminder's detail is now 32 rows in a 30-row pane, so History painted before scrolling and the precondition failed. The test now runs at `DOCKED_FOLD = (235, 38)`. There the pane is 16 rows and History starts at content row 21. Measured at heights 28-52: History is hidden from 44 down, and painted after `scroll_end` from 32 up. The precondition and the assertions are unchanged.
- **The profile trap.** Run one file per process with `TLDW_CONFIG_PATH` unset, tests failed with `RecoveryRequired: raw_source_selection_changed`:
  - `test_schedules_keyboard_map.py`: 15 of 15;
  - `test_schedules_responsive_floor.py`: 28 of 28;
  - `test_schedules_automations_tab.py`: 34 of 46;
  - one test in `test_ux_batch6.py` and three in `test_ux_batch7.py`.

  Each file now has `pytestmark = pytest.mark.bootstrap_profile`, as `test_reminder_form.py` does. None of these files is in a shared-process UI lane.
- **Stale Lab harnesses** (red on dev under the trap):
  - `test_ollama_path_autofills_when_found` built `LLMManagementWindow(None)`. The llama.cpp setup view attaches its connection owner to the app instance, so compose raised AttributeError. The Ollama body also mounts, and autofills, only on its first selection. The test now uses `_build_test_app()`, selects the Ollama view and waits within a bound.
  - `test_ux_batch7`'s bare MagicMock app gave the setup view a mock draft. The harness now uses `_build_test_app()`, with `notify` kept as a mock.
- **The queue painted a measured row at header width** (product). The floor test failed 2 of 5 serial runs: the row painted as `Night`, though the table had measured it (Title 15 wide). Textual 8 measures new rows on `Idle`, after a frame may already have drawn them, and its line and cell caches omit column width. So the stale lines survived for seconds. `MCPToolsTable` already worked around this cache. The queue now uses `_QueueTable`, which clears those caches before it measures. The helpers also wait for that measure before they repaint and return. A 40-iteration probe in one process: plain `DataTable` 10 of 40 failed, `_QueueTable` 40 of 40 passed.

**Round 2 evidence** (final head, run through `run.sh`, `TLDW_CONFIG_PATH` unset):
- The light plan from `tier_policy.select_changes(changed_paths(09b7580d57, head))` has 90 targets in 26 files. Run as `run_light` runs it (one process per file, serial, `--timeout=180`, plus `Tests/CI` at `-n 4`): 27 processes, 2,831 passed, 3 skipped, 0 failed. The responsive-floor file is included; it was red twice before the `_QueueTable` fix.
- Every changed test file whole at `-n 4`, one process per file: 12 files, 458 passed, 0 failed (workbench 182, keyboard map 15, automations 46, responsive floor 28, transfer actions 13, notification observer 14, reminder edit identity 8, reminder form saves 11, Evals screen 94, portrait generate 39, ux_batch6 2, ux_batch7 6).
- The two named flakes, 60 copies each at `-n 4` under eight CPU burners: 120 of 120 passed (1-minute load 10.9).
- Gates: `ruff --select F` on the changed files, `Tests/lint/ruff_gate.py` (1013 ≤ 1099), `check_ui_pr_gate_census.py` (3328), `check_markup_interpolation.py` and `preflight.sh` (python3.12) all passed.

**Files.**
- Tests: `Tests/UI/schedules_test_helpers.py`, seven `Tests/UI/test_schedules_*.py` files, `test_evals_screen.py`, `test_personas_portrait_performance_generate.py`, `test_ux_batch6.py`, `test_ux_batch7.py`.
- Product: `schedules_workbench.py`, `evals_screen.py`, `portrait_composition_generation.py`, `portrait_performance.py`.
<!-- SECTION:NOTES:END -->
