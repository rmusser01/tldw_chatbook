---
id: TASK-47810
title: Fix the four Architecture reds PR 4251 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 00:44'
updated_date: '2026-12-19 06:00'
labels:
  - architecture
  - dev-red
  - watchlists
  - schedules
dependencies: []
references:
  - Tests/Architecture/test_app_string_lookup_census.py
  - Tests/Architecture/test_guarded_modal_quit_census.py
  - Tests/Architecture/test_layer_direction.py
  - Tests/Architecture/test_timer_path_static_update_inventory.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4251 (TASK-47560, Watchlists daily briefing and schedules) merged into dev at `d0ba78b6bb` on a light-tier CI run
that did not run `Tests/Architecture`. Four architecture guards are now red on dev:

1. The UI app-lookup census reads 1312 literal `getattr`/`hasattr` lookups on the app against a pin of 1306.
2. `BriefingScheduleDialog` refuses Escape while it saves, but nothing decides what Ctrl+Q does there, so Ctrl+Q quits
   straight past an in-flight schedule save.
3. `DB/Subscriptions_DB.py` imports two Scheduling (domain) services, an upward DB -> domain import.
4. `BriefingSummary._load` updates its summary line with the default `layout=True` on the Schedules 60-second clock,
   so every tick arms a whole-screen reflow even when nothing changed.

Every PR into dev that runs the Architecture tier is blocked until these are fixed at their cause.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The UI app-lookup census passes at its existing pin: the lookups #4251 added reach their services through explicit accessors
- [x] #2 Ctrl+Q while the briefing schedule dialog saves says it is still working and stays; once idle it quits as before
- [x] #3 Subscriptions_DB imports nothing from the Scheduling layer at run time, and schedule saves and scheduled claims behave as before
- [x] #4 A Schedules clock tick that changes nothing does not repaint or lay out the briefing summary; a changed summary still updates
- [x] #5 Tests/Architecture is green apart from reds proven to exist on dev without this change
- [x] #6 A schedule save that finishes while Ctrl+Q's question covers the dialog closes it once Wait uncovers it
- [x] #7 The new UI tests run in the PR gate census
- [x] #8 The queue-CI flake in test_key_bound_edit_refuses_on_a_transferring_row is reproduced and its cause shown, with whether #4251 caused it
- [x] #9 Every test file the PR changes passes whole, one process per file as the light tier runs it, and a briefings load superseded by a newer one no longer fails an Artifacts test's worker wait
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no (no rule or design change; each fix follows its guard's own precedent).

1. Layer direction: `validate_daily_time` checks the store's own write invariant (the HH:MM CHECK constraint lives in
   the same table), so it moves into a stdlib-only DB-layer module; `Scheduling/services/briefing_clock.py` imports it
   from there (domain -> DB). The scheduled-claim refusal after a lost date claim is raised by the claim object the
   Scheduling layer passes in (`ScheduledBriefingClaim.refuse()`), as `check()` already is. Pin the refusal-and-rollback
   path with a test.
2. App lookups: one explicit accessor per service where #4251 repeated the by-name lookup. Watchlists:
   `WatchlistsCollectionsScreen._scheduler_loop()` for the screen, the schedule dialog and feed checks; the banner reads
   the demo service through one accessor. Schedules: `BriefingSummary` reads the store through one accessor and gets the
   workbench's scheduler-loop accessor passed in, which `_run_reminder_now` also uses.
3. Ctrl+Q: `BriefingScheduleDialog.confirm_quit` answers `refuse_quit_while_working` while a save runs, True otherwise;
   CONFIRM_QUIT census row; real-app Ctrl+Q test and the stand-in hook rows.
4. Timer path: keep the tick reload (a read failure on the tick is tested behaviour) but equality-gate both summary
   writes on `Static.content`, and classify the site NOT-PER-TICK; test that an unchanged tick does not update.
5. Re-measure touched size-ratchet rows; run Tests/Architecture serially (CI mode), Scheduling, Subscriptions DB and
   Watchlists/Schedules UI tests, ruff F, ruff_gate, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All four guards are fixed at their cause. No pin was raised to hide code; one size row was raised by its own accessor's
lines.

1. **App lookups (1312 -> 1306, pin unchanged).** A per-file census diff (dev^1 -> dev) showed where #4251's +6 came
   from. Each service now has one accessor: `WatchlistsCollectionsScreen._scheduler_loop()` (screen receipt, schedule
   dialog review, feed-check reload), `DailyBriefBanner._demo_service()`, `BriefingSummary._subscriptions_db()`, and
   `SchedulesWorkbench._scheduler_loop()`, passed into `BriefingSummary` and used by Run now too.
2. **Ctrl+Q.** `BriefingScheduleDialog.confirm_quit` answers `refuse_quit_while_working(..., "The schedule is still
   saving.")` mid-save and True otherwise (Back discards an unsaved draft without asking too). Added the CONFIRM_QUIT
   census row, a real-`TldwCli` Ctrl+Q test, a stand-in hook row and a User Guide sentence.
3. **Layer direction.** `validate_daily_time` checks the store's own write rule, so it moved to the stdlib-only
   `DB/briefing_daily_time.py`; `briefing_clock` re-imports it from there (domain -> DB). The lost-date-claim refusal
   is now `ScheduledBriefingClaim.refuse()`, called on the claim the Scheduling layer passes in, as `check()` already
   was. A new test pins the refusal and the briefing rollback.
4. **Timer path.** The 60 s tick still reloads the summary (a failed read on the tick is tested behaviour). Both writes
   go through `BriefingSummary._write`, which skips the update when `Static.content` is unchanged. The site is
   classified NOT-PER-TICK, and a test proves an unchanged tick writes nothing while a changed one still paints.
5. **Close after Wait.** The Ctrl+Q guard made one shape reachable. `_save` closed the dialog with
   `dismiss_safe_once`, which refuses while "Quit while still working?" covers the dialog, so after Wait the saved
   dialog stayed open. It now uses `dismiss_safe_once_when_on_top`, like the fork and interview modals
   (TASK-33622.15). Back and Escape keep `dismiss_safe_once`: they are presses on the top dialog, gated on `saving`.
   BriefingDestination, #4251's other new modal, closes only on button presses. The real-`TldwCli` test
   `test_a_schedule_save_that_finishes_under_the_quit_question_closes_after_wait` drives the Watchlists screen's own
   save. It holds the store write, and the scheduler loop does not tick, so no briefing is generated and no provider
   is reached.

**Red before / green after.** At base, the 4 Architecture files gave 4 failed and 96 passed (the four named tests).
Each new test failed on its assertion before its fix: "DID NOT RAISE BriefingNotDue" under a no-op `refuse()`
mutant, "Ctrl+Q quit straight past BriefingScheduleDialog...", an unchanged tick that wrote the summary line, and
"timed out waiting for the saved schedule dialog to close once Wait uncovered it" (every run before the switch).

**Rebases.** The branch was first rebased onto dev `e7a957f21f` (#4279) without conflicts. After review r1 it was
rebased onto `b030ecf5cb` (#4126). The only conflict was the census tail and floor, where #4126 appended one file;
both sides were kept. The counts below, up to "Size rows", are from before both rebases, on dev `d0ba78b6bb`.

**Verification before the rebase (2026-12-19).** Whole `Tests/Architecture`, serial in CI mode: 1637 passed, 5 skipped. Boot
ratchets plus the preimport payload budget: 23 passed. Preflight, `ruff --select F` (package) and `ruff_gate`: green.
`Tests/Scheduling`: 1170 passed, 8 failed. All 8 also fail at dev and at #4251's first parent (`_maintenance_tasks`
AttributeError, heartbeat). In the Subscriptions DB, Watchlists and Schedules UI files: 2008 passed, 379 failed.
374 of those fail identically at dev base, 279 of them the local `RecoveryRequired: raw_source_selection_changed`
trap. The other 5 nodes, rerun 3 rounds on head and base, fail in both (load-timing flakes).
`test_committing_edit_on_a_server_owned_row_persists_under_its_own_owner` failed in 4 of 12 base runs.

**Size rows.** `Subscriptions_DB.py` 6996 -> 6992. `schedules_workbench.py` 5544 -> 5547 (the accessor; owner rule
2026-10-04). `watchlists_collections_screen.py` 14227 -> 14220 (dev's exact size).

**Census.** Appended to `scripts/ui_pr_gate_census.txt`:
- `test_app_quit_in_flight_modals.py::test_ctrl_q_waits_for_a_briefing_schedule_being_saved`
- `test_app_quit_in_flight_modals.py::test_a_schedule_save_that_finishes_under_the_quit_question_closes_after_wait`
- `test_scheduled_briefing_summary.py::test_an_unchanged_tick_leaves_the_summary_line_alone`
- `test_app_quit_in_flight_modals.py::test_a_save_after_a_conflict_shows_no_stale_failure_under_the_quit_question`
  (review r2)

After the rebase onto `b030ecf5cb`, `MINIMUM_FILES` is 3328 + 3 = 3331, since #4126 raised it to 3328 first. Review
r2's test makes it 3331 + 1 = 3332. The first census commit's message still reads "3327 + 3 = 3330". Tail entries need no `ui_lane_durations.json` row (header,
TASK-43400), and neither file is serial-only. The M3 row below is a parameter of a test in
`test_modal_quit_in_flight_hooks.py`, which the census lists as a whole file, so it needs no row.

**Review r1.** The four guard fixes were kept. Every finding was fixed:
- **I1 (racy test).** The close-after-Wait test pressed the schedule button after a worker-only settle, and it set
  the kind Select as soon as Save existed. Under load, the button could be replaced mid-press, or the Select could
  be written before its children composed: 2 of the reviewer's 8 copies failed.
  - `_open_artifacts`'s own load sync (table, every worker settled, loaded row count) moved into
    `_show_loaded_artifacts`, which the test now shares.
  - The test opens the dialog through `_open_schedule_draft` and waits for `SelectCurrent #label` before writing
    the Select.
  - Stability: 10 runs of an untracked 8-copy probe at `-n 4` (the reviewer's shape), beside six 20-minute CPU
    burners (load average about 22-30 on 18 cores): 80 of 80 passed.
- **M1.** `_save`'s `finally` re-reviewed the pre-save row on every end. A save that landed under the quit question
  therefore showed "Setup or timing changed. Review again before saving." until Wait. It now renders only when the
  save did not land. The close-after-Wait test asserts the line is absent. With the old render restored as a mutant,
  that assertion failed with "a saved schedule reads 'Setup or timing changed. Review again before saving.'" This
  fixed only a first save; review r2's N1, below, covers a save after a conflict or failure.
- **M2.** `quit_while_working`'s docstring now lists the dialog's save among the after-Wait closers.
- **M3.** `forget_quit_refusal(self)` runs in `_save`'s `finally`, as in PortraitRegionEditor, and the docstring
  moves the dialog to the per-operation list. A `briefing-schedule` row joins
  `test_the_next_operations_first_ctrl_q_refuses_again`. With the call removed as a mutant, it failed with "the second
  operation's first Ctrl+Q must refuse" (1 == 2). With the call, it passes.
- **M4.** The User Guide now covers the repeated Ctrl+Q question, the close after Wait and each save's own first
  refusal, worded like `console/branching-and-rewind.md`.

**Queue-CI flake: diagnosis only, not caused by #4251 or this branch.**
`test_schedules_transfer_actions.py::test_key_bound_edit_refuses_on_a_transferring_row` failed in #4126's queue CI.
- **Reproduction.** An untracked 12-copy probe kept the module's `bootstrap_profile` mark and recorded every
  notify from the push on. Run 5 times at `-n 4` under the same load, 6 of 60 copies failed.
- **Every failure was the same.** When the actions ran, the queue table had **0 rows** (cursor 0, nothing
  selected, no earlier notify). Both actions answered "Nothing to edit — select a task first." and "Nothing to
  enable or disable — select a task first." No stray message and no briefing row were involved.
- **Cause.** The workbench loads its queue asynchronously, and the test syncs on a single `pilot.pause()` after the
  push and another after setting the cursor.
- **Not #4251.** The same probe at #4251's first parent `9408f19d0d`, alternated with head under the same load,
  failed the identical way: 3 of 180 copies there in all, and 2 of 60 in the alternated rounds, where head
  failed 1 of 60.
- **Siblings with the same shape** (push, one pause, then a table read or selection): 27 sites in
  `test_schedules_{keyboard_map,notification_observer,transfer_actions,workbench}.py`. One of them is
  `test_schedules_workbench.py:1088`, `test_committing_edit_on_a_server_owned_row_persists_under_its_own_owner`,
  the "row_count 0 == 1" flake that failed 4 of 12 base runs above.
- **Fix to route.** Wait for the loaded row count, not a pause. No shared wait helper exists in
  `schedules_test_helpers.py`.

**Review r2, N1.** The status line is written only by `_render_review`, and after M1 a landed save no longer
re-renders. So after a conflicted or failed save, its "Setup or timing changed. Review again before saving." (or
"Could not save..." or "Could not verify...") stayed up through the next save. Under "Quit while still working?"
it read as if the save that landed had not.
- The fix: Save now clears the line as it starts, in `on_button_pressed` beside disabling the scroll. That
  matches what the user should see while saving: the old notice is about the previous attempt.
- The close-after-Wait test's body became `_save_lands_under_the_quit_question(conflict_first=...)`, and the
  original test keeps its node id. Its new sibling,
  `test_a_save_after_a_conflict_shows_no_stale_failure_under_the_quit_question`, wraps the command service's
  `set_briefing_schedule` after mount to return a conflict once. It waits for the conflicted dialog to ask for
  another review, saves again under the quit question, and asserts the line is gone.
  - On head `a061ba59d9`, without the fix, it failed with "a saved schedule reads 'Setup or timing changed. Review
    again before saving.'" while the original test passed. With the fix it passes.
  - The M3 stand-in's `query_one` now accepts the `Static` type argument.
- Stability: an untracked 8-copy probe of both tests (4 copies each), 4 runs at `-n 4`, at load averages of 37-47
  from other work on the machine: 32 of 32 passed.

**PR #4286's light tier: a superseded briefings load.** The required dev smoke (CI job 155648948678) runs
`test_watchlists_artifacts_pane.py` whole because this PR edits it. In that run,
`test_casting_a_non_complete_briefing_refuses_naming_the_status` failed at its bare
`host.workers.wait_for_complete()` (line 2511) with `WorkerCancelled`. Review r2 had seen it fail once locally under
load.
- Cause: the workers were logged at the raise (an untracked probe wrapping `WorkerManager.wait_for_complete`). In all
  5 failures, the only worker left was a running `refresh` in the exclusive `wl-briefings-load` group. A newer
  briefings load had replaced the one the wait held, and Textual's gather re-raised that supersede as a failure.
- Repro: 60 copies at `-n 4` beside six bounded CPU burners failed 7 of 60, all at line 2511. The logging run failed
  5 of 60.
- Fix: all 13 direct waits in the file, including `_open_schedule_draft`'s, now go through the file's existing
  `_settle_workers`. The helper `_show_loaded_artifacts` already used it. It skips a cancelled worker, waits for the
  one that replaced it, and still raises `WorkerFailed` for a worker that errored. An untracked check confirmed this:
  a worker raising `RuntimeError` made `_settle_workers` raise `WorkerFailed`. This matches the Schedules fix on
  bd/devfix-schedules-sync (TASK-47811).
- After: 2 runs of the 60 copies plus the `WorkerFailed` check, under the same burners: 122 of 122 passed (120
  copies).
- Every file the PR changes, run whole as `scripts/ci/run_light.py` runs it (one process per file, serial,
  `--timeout=180`, `TLDW_CONFIG_PATH` unset), with the burners still running: 487 passed, 0 failed. The breakdown is
  guarded census 7, module size ratchet 217, timer inventory 19, occurrence claim 20, quit in-flight modals 21, modal
  hooks 49, briefing summary 8, artifacts pane 146. On the rebased head `9356fba342`, without burners, the artifacts
  pane file passed 146 of 146 again.

**Verification on the final head (2026-12-19), rebased on `09b7580d57`.** Dev's two new commits touch none of this
PR's files, so the rebase was clean and the census floor stays 3332.
- `Tests/Architecture` plus the payload budget, serial in CI mode, at `9356fba342`: 1639 passed, 5 skipped, 0 failed.
- Review r2's run at `deae634978`: `test_app_quit_in_flight_modals.py`, `test_modal_quit_in_flight_hooks.py`,
  `test_scheduled_briefing_summary.py` and `Tests/Watchlists/test_briefing_schedule_dialog.py` (-n 4): 86 passed.
- `Tests/Watchlists` (-n 4), at review r1's head `a061ba59d9`: 1168 passed, 4 failed. The 4 are exactly the base reds review r1 found failing on
  `e7a957f21f` too: `test_load_tree_data_failure_notifies_the_user`,
  `test_tree_snapshot_owns_complete_aggregate_rows_not_management_cache` and both `test_watchlists_sweep_ceiling.py`
  nodes.
- `check_ui_pr_gate_census.py`: OK, 3332 at floor 3332.
- `ruff --select F` (package and changed files) and `ruff_gate`: green. `preflight.sh` with python3.12, on the commit
  that records these notes: all checks passed.

**Files.** New `tldw_chatbook/DB/briefing_daily_time.py`. Changed `DB/Subscriptions_DB.py`,
`Scheduling/services/briefing_clock.py`, `Scheduling/services/briefing_projection.py`,
`UI/Screens/scheduling/{briefing_summary,schedules_workbench}.py`, `UI/Screens/watchlists_collections_screen.py`,
`UI/Watchlists_Modules/{briefing_schedule_dialog,daily_brief_banner,feed_checks}.py`,
`Widgets/quit_while_working.py` (docstring), `Docs/User_Guide/watchlists.md`,
`Tests/Watchlists/test_watchlists_artifacts_pane.py` (shared load helper; every worker wait through `_settle_workers`), `scripts/ui_pr_gate_census.txt`,
`scripts/check_ui_pr_gate_census.py`, and the Architecture/UI/Scheduling tests named above.
<!-- SECTION:NOTES:END -->
