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
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write two mounted-screen tests in `Tests/UI/test_personas_workbench.py`, with the real refresh worker and no patch of `_refresh_rows_after_delete`: a staying bulk delete of marked personas, and a persona Actor Pack activation in Personas mode (dialogs and import controller faked, the screen's refresh path real). Show both red on the unfixed code.
2. Drop the `await` before `self._refresh_profile_rows_worker()` at both sites. Calling the method already starts the worker; that is how the single-item delete, the mode switch and Retry use it. Do not wait for the worker: the persona toast never depended on the repaint (the single delete toasts first), the title/console sync after it reads no rows, and the worker reports its own failures. A `worker.wait()` would also need `WorkerCancelled` suppressed, since an exclusive reload can supersede it.
3. Re-shape the Actor Pack workflow tests' fake screen so its refresh is a plain call, as the real one is. Its "refresh breaks" case then raises when the refresh is started, which the real code can still meet.
4. Census the new nodes in `scripts/ui_pr_gate_census.txt` and raise the floor in `scripts/check_ui_pr_gate_census.py` by the same count. Run all of Tests/CI.
5. List every hit of an AST scan for awaits of `@work` (and `wizard_work`) methods across `tldw_chatbook/` and `Tests/` in the notes. Fix the reachable ones here, or file them as TASK-47524/47525.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Fix.** Dropped the `await` before `self._refresh_profile_rows_worker()` in `_refresh_rows_after_delete` (bulk delete) and `_refresh_after_actor_pack_activation` (`tldw_chatbook/UI/Screens/personas_screen.py`). The call now just starts the worker, as the single delete, the mode switch and Retry already did. The line count is unchanged (17,191), so the file's exact size row still holds.

**Why the worker is not waited for.** F-040 put the bulk summary toast after the reload. Waiting would keep that order, but the order has no effect for personas:
- the single persona delete already shows its toast before the reload;
- `_sync_title_and_console_actions` after the reload reads selection state, not rows;
- the worker logs its own read and render failures and never raises into the caller.

`await worker.wait()` would also need `WorkerCancelled` suppressed, because an exclusive reload in the same group can supersede the worker. That is more code for no visible change. The Actor Pack refresh step's `except` still counts a failure to *start* the worker.

**Tests** (`Tests/UI/test_personas_workbench.py`, mounted `PersonasTestApp`, real persona list worker, `_refresh_rows_after_delete` not patched):
- `TestBulkLibraryActions::test_bulk_delete_marked_personas_keeps_the_app_running` marks 2 of 3 personas with the `m` key and presses the marks bar's Delete. It checks that the app is still running, the 2 deletes landed, only `persona:p-1` is listed, and "Deleted 2 personas." was shown exactly once. Red on the unfixed code: `assert 1 is None` on `return_code`, with `WorkerFailed: Worker raised exception: TypeError("object Worker can't be used in 'await' expression")`.
- `TestActorPackActivationRefresh::test_persona_activation_in_personas_mode_reports_no_failed_refresh` runs `_import_actor_pack_from_path` on the mounted screen in Personas mode. Only the import controller and the review dialog are faked. Red on the unfixed code: `'Actor Pack activated. Some views could not refresh.' != 'Actor Pack activated.'`. Green after the fix, and the imported persona is listed.
- `Tests/UI/test_actor_pack_import_workflow.py`: the fake screen's `_refresh_profile_rows_worker` was an `async def`, which hid the bug. It is now a plain call, matching the real method's shape, and the "one refresh breaks" case raises when the refresh starts.
- Both new tests enter `scripts/ui_pr_gate_census.txt` as node ids, because the workbench file is node-split and the light tier runs only its censused nodes. Floor 3221 -> 3223 in `scripts/check_ui_pr_gate_census.py`.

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

**Verification** (2026-12-15, branch `arch/bl-awaited-worker` on dev `d4fd6e59f3`):
- light-job selection run CI-like (`RUN_NO_CONFIG_PATH=1`, 32 targets): 343 passed;
- `Tests/CI`: 2459 passed, 2 skipped;
- whole `Tests/Architecture`, serial, CI-like: 1614 passed, 5 skipped (size ratchet included);
- `ruff --select F` clean, `Tests/lint/ruff_gate.py` rc 0, `scripts/preflight.sh` passed.

No User Guide page describes the behaviour that was wrong.

Open PR #4033 moves the Actor Pack line and keeps its `await`, so the two will conflict. That is expected.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
