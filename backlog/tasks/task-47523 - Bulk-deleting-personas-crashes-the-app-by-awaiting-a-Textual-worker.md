---
id: TASK-47523
title: Bulk-deleting personas crashes the app by awaiting a Textual worker
status: Done
assignee:
  - '@claude'
created_date: '2026-12-15 07:50'
labels:
  - personas
  - bug
  - crash
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`PersonasScreen._refresh_profile_rows_worker` is a Textual `@work` method, so calling it starts a worker and returns a `Worker`, which cannot be awaited. Two places await it.

- **Bulk delete in Personas mode.** Marking personas and pressing the marks bar's Delete deletes them, and then the delete worker raises `TypeError: object Worker can't be used in 'await' expression` while reloading the list. Textual turns that into `WorkerFailed`, and the app exits. This has been so since F-040 (2026-08-04). No test caught it: the bulk-delete tests only cover characters.
- **Actor Pack activation in Personas mode.** The same `TypeError` is caught by the refresh step's `except Exception`. So every persona Actor Pack activated while the user is in Personas mode reports "Actor Pack activated. Some views could not refresh." even when every view refreshed. The workflow tests use a fake screen whose refresh is a plain coroutine, which hid it.

A whole-codebase scan for the same mistake (an `await` of a `@work` method) is part of this task, so that any other copy is found rather than met by a user.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Bulk-deleting marked personas while staying on the Personas screen keeps the app running, removes the deleted rows from the list, and shows the summary toast exactly once
- [x] #2 Activating a persona Actor Pack while in Personas mode reports "Actor Pack activated." with no false "Some views could not refresh."
- [x] #3 Both are proven by tests that drive the mounted screen and its real refresh worker, fail on the unfixed code, and pass after the fix
- [x] #4 Every `await` of a Textual `@work` method in the codebase has been found and listed; each reachable one is fixed with a test here or filed as its own task
- [x] #5 A Delete pressed (marks bar or Inspector) while a delete is still finishing shows "A delete is still finishing." and starts no second delete, proven by a mounted-screen test with the real worker that fails on the unfixed code
- [x] #6 Deleting the open persona shows "Deleted." only once the deleted row has left the list, proven by a mounted-screen test with the real worker that fails on the unfixed code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write two mounted-screen tests in `Tests/UI/test_personas_workbench.py`, with the real refresh worker and no patch of `_refresh_rows_after_delete`: a staying bulk delete of marked personas, and a persona Actor Pack activation in Personas mode (dialogs and import controller faked, the screen's refresh path real). Show both red on the unfixed code.
2. Drop the `await` before `self._refresh_profile_rows_worker()` at both sites. Calling the method already starts the worker; that is how the single-item delete, the mode switch and Retry use it. Do not wait for the worker: the persona toast never depended on the repaint (the single delete toasts first), the title/console sync after it reads no rows, and the worker reports its own failures. A `worker.wait()` would also need `WorkerCancelled` suppressed, since an exclusive reload can supersede it.
3. Re-shape the Actor Pack workflow tests' fake screen so its refresh is a plain call, as the real one is. Its "refresh breaks" case then raises when the refresh is started, which the real code can still meet.
4. Census the new nodes in `scripts/ui_pr_gate_census.txt` and raise the floor in `scripts/check_ui_pr_gate_census.py` by the same count. Run all of Tests/CI.
5. List every hit of an AST scan for awaits of `@work` (and `wizard_work`) methods across `tldw_chatbook/` and `Tests/` in the notes. Fix the reachable ones here, or file them as TASK-47524/47525.

Review r3:
6. A Delete pressed while a delete is still finishing (marks bar or Inspector) shows "A delete is still finishing." instead of a debug log line. Mounted test that holds the bulk delete's persona reload and presses both Deletes; red first.
7. The single persona delete waits for its list reload (through `_wait_unless_superseded`) before "Deleted.". Mounted test recording the rows at that toast; red first.
8. Move `_refresh_rows_after_delete`'s body to `character_avatar_helpers._refresh_kind_rows`, alias it in the class, restore the blank line removed in r2, and re-pin the size row to the measurement. Reword the superseded-wait comment and docstring.
9. Test the helper's `WorkerFailed` path in the Actor Pack workflow file, with a negative control.
10. Collapse the census floor and comment history into one entry each; census the new node ids.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Fix.** Both sites in `tldw_chatbook/UI/Screens/personas_screen.py` no longer await the `Worker` itself: `_refresh_rows_after_delete` (bulk delete) and `_refresh_after_actor_pack_activation`. Each now starts the worker and waits for it through `_wait_unless_superseded`, a new helper in `UI/Persona_Modules/personas_preview_coordinator.py`. The toast therefore follows the redraw, as it does for characters on both paths: each character branch awaits `refresh_character_list()` before its toast.

The helper waits for the worker:
- If a newer exclusive reload in `personas-list-refresh` cancelled it, the wait counts as done. A bare `wait()` would raise `WorkerCancelled` into the delete worker and end the app.
- If the WAITER itself is being cancelled (`asyncio.current_task().cancelling()`), it re-raises `CancelledError`.

**Trap: Textual swallows the waiter's own cancellation (review r2).** Textual 8.2.8's `Worker.wait()` catches the `CancelledError` of the task that is waiting and reports it as `WorkerCancelled` too. So `contextlib.suppress(WorkerCancelled)`, used in r1, also swallowed the delete worker's own cancellation. Leaving Personas mid-reload removes the screen (the route is not reusable) and cancels its workers. With that suppress, the cancelled delete worker ended SUCCESS, synced the title on the removed screen, and posted "Deleted 2 personas.". The Console's `wiring.py` refresh handles the same trap the same way.

**What the user sees when they leave mid-reload.** The deletes have already happened. There is no summary toast, and the list is read again on the next visit. Characters behave the same on dev: their `await refresh_character_list()` in the cancelled worker raises, so the toast is skipped. Personas had no earlier working behaviour to compare with, because since F-040 their bulk path always crashed.

**Deviation from the plan (reviews r1, r2).** The first commit only started the worker, on the grounds that the order did not matter. Review r1's probe showed the bulk toast was posted while the deleted rows were still listed, so r1 waited for the worker with `suppress(WorkerCancelled)`. Review r2 replaced that suppress with the helper, for the trap above.

**Size.** `personas_screen.py` measures 17,184 lines, and its row in `Tests/Architecture/test_module_size_ratchet.py` is re-pinned from 17,191 to that measurement. r2 had kept the exact row by deleting an unrelated blank line; r3 restores it and offsets the lines by moving `_refresh_rows_after_delete`'s body to `character_avatar_helpers._refresh_kind_rows(screen, kind)`. The class keeps the name as an alias, the shape the stacked TASK-47127 branch uses. `character_avatar_helpers.py` (391 lines) has no row. The r1 `contextlib`/`ExitStack` change is reverted.

**Review r3.**
- A Delete pressed while a delete is still finishing showed nothing: both latch sites (`_begin_delete_marked`, `_begin_delete_selection`) only logged at debug level. Since the bulk path now holds the latch through the persona reload, that window is longer. Both now show "A delete is still finishing." as a warning toast. The latch is unchanged.
- The single persona delete posted "Deleted." right after starting its reload. `_after_delete`'s else branch, which only personas reach (dictionary and lore return earlier in `_delete_entity`), now waits through `_wait_unless_superseded`, as the bulk path does.
- `_wait_unless_superseded`'s docstring and the persona branch's comment now say the toast follows the redraw unless a newer reload superseded the waited one, which then redraws on its own.
- `character_avatar_helpers` imports `_wait_unless_superseded` from `personas_preview_coordinator`, which imports nothing from `tldw_chatbook` at module level, so there is no import cycle.
- The census history from the review rounds is one floor (3221 -> 3227) and one comment block.
- Replacing the two debug lines drops `personas_screen.py`'s production diagnostic count 186 -> 184; `Docs/security/production-diagnostic-inventory.json` is regenerated after reading the two removed statements.
- `Docs/User_Guide/roleplay-chat-dictionaries.md` ("Deleting") gains one sentence: a Delete pressed before the reload ends says "A delete is still finishing.".
- Two places handle the Textual wait trap, and they are kept apart on purpose. Console's `wiring.py` waits on several workers it does not own and ignores their failures, so its semantics differ, and sharing one helper would pull Console into a persona hotfix.

**Tests** (`Tests/UI/test_personas_workbench.py`: mounted `PersonasTestApp`, real persona list worker, `_refresh_rows_after_delete` not patched):
- `TestBulkLibraryActions::test_bulk_delete_marked_personas_keeps_the_app_running` marks 2 of 3 personas with the `m` key and presses the marks bar's Delete. It checks that the app keeps running, the 2 deletes land, only `persona:p-1` is listed, "Deleted 2 personas." is shown exactly once, and the deleted rows are already gone when that toast is posted (a notify spy records the rows).
  - Red with the original `await`: `assert 1 is None` on `return_code`, with `WorkerFailed: Worker raised exception: TypeError("object Worker can't be used in 'await' expression")`.
  - Red with the plain call: the rows at the toast were `('persona:p-1', 'persona:p-2', 'persona:p-3')`.
- `TestBulkLibraryActions::test_bulk_delete_survives_a_newer_reload_superseding_its_wait` starts a newer exclusive reload while the waited-on one is mid-read. The app keeps running, the toast is shown once, and the list is right. With the suppress removed (a bare `wait()`) it fails: `return_code` 1, `WorkerFailed: Worker raised exception: WorkerCancelled(...)`.
- `TestActorPackActivationRefresh::test_persona_activation_in_personas_mode_reports_no_failed_refresh` runs `_import_actor_pack_from_path` on the mounted screen in Personas mode. Only the import controller and the review dialog are faked. It checks for "Actor Pack activated." with no "could not refresh", and that the imported persona is already listed when the toast is posted.
  - Red with the original `await`: the "Some views could not refresh." suffix.
  - Red with the plain call: the rows at the toast were only `('persona:p-1',)`.
- `Tests/UI/test_actor_pack_import_workflow.py`: the fake screen's `_refresh_profile_rows_worker` was an `async def`, which hid the bug. It now returns an object with an awaitable `wait()`, like a Worker. The "one refresh breaks" case raises when the refresh starts.
- `TestBulkLibraryActions::test_leaving_personas_mid_reload_cancels_the_bulk_delete_tail` leaves Personas with `switch_screen(Screen())` while the delete worker waits for its reload. The deletes have landed, the delete worker ends CANCELLED, and on the removed screen there is no title sync and no toast. With a plain `suppress(WorkerCancelled)` it fails: `([SUCCESS], ['x'], ['Deleted 2 personas.']) != ([CANCELLED], [], [])`.
- `TestBulkLibraryActions::test_delete_pressed_while_a_delete_finishes_warns_and_starts_none` (r3) holds the bulk delete's persona reload, marks the open persona, and presses the marks bar's and the Inspector's Delete. Each shows the warning; there is one confirm, the deletes are `["p-2", "p-3"]`, and "Deleted 2 personas." is shown once after the release. Red on the unfixed code: `TimeoutError` waiting for the first warning, after the setup asserts passed.
- `TestDelete::test_single_persona_delete_toasts_after_the_list_redraw` (r3) deletes the open persona and records the rows when "Deleted." is posted. Red on the unfixed code: `('persona:p-1', 'persona:p-2') != ('persona:p-2',)`.
- `Tests/UI/test_actor_pack_import_workflow.py::test_a_failed_persona_reload_worker_is_reported_as_a_failed_refresh` (r3): the fake worker's `wait()` raises `WorkerFailed(...)`, and the activation reports "Actor Pack activated. Some views could not refresh.". Negative control: with the helper swallowing `WorkerError` it fails (`'Actor Pack activated.' != 'Actor Pack activated. Some views could not refresh.'`); restored, `git diff` empty.
- All six workbench pins are in `scripts/ui_pr_gate_census.txt` as node ids, because the workbench file is node-split. Floor 3221 -> 3227 in `scripts/check_ui_pr_gate_census.py`.

**Whole-codebase scan (AC#4).** An AST scan (stdlib `ast`) looked for awaits of methods decorated with Textual `@work` or the wizard's `wizard_work`, which also returns a Worker. It matched `self.<name>(...)` against the class and its bases, `<obj>.<name>(...)` and bare names by name across the tree, plus `run_worker` / `run_wizard_worker` calls and those calls wrapped in `create_task` / `gather` / `wait_for` / `shield` / `ensure_future`.
- `tldw_chatbook/` (3,100 files, 189 decorated defs): 35 hits. The only real ones are the two fixed here, `personas_screen.py` 5331 and 15640. The other 33 are plain `async def`s that share a name with a worker on an unrelated class:
  - `_read` in `console_workflow_preparation.py`, `workflow_wave.py` and `Web_Server/serve.py`;
  - `_load` in `chunking_lab_screen.py`, `console_workflow_status.py` and `plugin_review_modal.py`;
  - `load_page` (the Collections capture controller);
  - `_generate` in `portrait_performance.py` and `briefing_handler.py`;
  - `ChatScreen._retrieval._execute_console_library_rag_search` (a `retrieval.py` method);
  - `coordinator.launch`, and Playwright's `chromium.launch`.
- `Tests/`: 100 hits. All are name collisions: Playwright `launch`, a test-local `TestApp.activate`, and plain `_read` / `_load` / `load_page`.
- No hit awaits `run_worker` or `run_wizard_worker`. Nothing to file.

**Verification** (2026-12-16 UTC, after review r3; branch `arch/bl-awaited-worker` on dev `a381d6bc93`; CI-like, `RUN_NO_CONFIG_PATH=1`):
- the six workbench pins plus `Tests/UI/test_actor_pack_import_workflow.py`, `-n 4`: 13 passed.
- Light-job selection from `origin/dev` (merge base `a381d6bc93`, 37 targets, `full: False`): 339 passed, 9 failed at load 80-94. The 9 are outside this change's paths: 4 `test_personas_subscription_readiness.py` nodes ("Checking Claude" status asserts) and 5 params of `test_roleplay_hostile_names.py::test_the_header_item_label_and_server_label` (`KeyError('pack_id')`, as in r2). All 11 nodes of those functions passed on re-run at head (`-n 2`, load 91).
- Whole `Tests/Architecture`, serial: 1613 passed, 5 skipped, 1 failed. The red was the production diagnostic inventory, for the two removed debug lines: `check_persistent_diagnostic_inventory.py --statements --since 1466b29f1f` listed exactly those two removals (0 moved, 0 added). The pin was regenerated, and that file then passed (80 passed, 1 skipped); it is the only `Tests/Architecture` file that reads the pin.
- `Tests/Architecture/test_module_size_ratchet.py`, serial: 217 passed.
- Whole `Tests/CI`, `-n 4`: 2459 passed, 2 skipped.
- `Tests/Performance/test_screen_preimport_payload_budget.py` and `Tests/Docs/test_user_guide_contract.py`: passed.
- `ruff --select F` on the changed files: clean. `Tests/lint/ruff_gate.py`: rc 0. `scripts/preflight.sh`: rc 0 (UI census 3227/3227, textual worker contract "none new").
- Pre-existing red, not from this change: the three manifest-boundary tests in `Tests/LLM_Calls/test_summarization_diagnostic_privacy.py` fail with dev `a381d6bc93`'s own product and pin files restored. Their fixture pins a hash of the whole inventory, last refreshed 2026-11-13, and `origin/dev` has not touched it since.

No User Guide page described the behaviour that was wrong; r3 documents the new warning (above).

Open PR #4033 moves the Actor Pack line and keeps its `await`, so the two will conflict. That is expected.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
