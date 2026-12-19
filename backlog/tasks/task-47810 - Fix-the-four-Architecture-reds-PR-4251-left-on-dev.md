---
id: TASK-47810
title: Fix the four Architecture reds PR 4251 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 00:44'
updated_date: '2026-12-19 03:10'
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
"timed out waiting for the saved schedule dialog to close once Wait uncovered it" (every run before the switch;
3 of 3 green after).

**Rebase.** Rebased onto dev `e7a957f21f` (#4279) without conflicts; the counts below up to "Size rows" are from
before the rebase, on dev `d0ba78b6bb`.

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

`MINIMUM_FILES` is 3327 + 3 = 3330. Tail entries need no `ui_lane_durations.json` row (header, TASK-43400), and
neither file is serial-only.

**Verification on the rebased head (2026-12-19).**
- Whole `Tests/Architecture`, serial in CI mode, at `7f594cbf80`: 1637 passed, 5 skipped, 0 failed.
- The payload budget, `test_app_quit_in_flight_modals.py`, `test_modal_quit_in_flight_hooks.py`,
  `test_scheduled_briefing_summary.py` and `Tests/Watchlists/test_briefing_schedule_dialog.py` (-n 4): 86 passed.
- `check_ui_pr_gate_census.py`: OK, 3330 at floor 3330. The Tests/CI census and UI lane tests: 380 passed.
- `ruff --select F` and `ruff_gate`: green. `preflight.sh` with python3.12: all checks passed.

**Files.** New `tldw_chatbook/DB/briefing_daily_time.py`. Changed `DB/Subscriptions_DB.py`,
`Scheduling/services/briefing_clock.py`, `Scheduling/services/briefing_projection.py`,
`UI/Screens/scheduling/{briefing_summary,schedules_workbench}.py`, `UI/Screens/watchlists_collections_screen.py`,
`UI/Watchlists_Modules/{briefing_schedule_dialog,daily_brief_banner,feed_checks}.py`,
`Widgets/quit_while_working.py` (docstring), `Docs/User_Guide/watchlists.md`, `scripts/ui_pr_gate_census.txt`,
`scripts/check_ui_pr_gate_census.py`, and the Architecture/UI/Scheduling tests named above.
<!-- SECTION:NOTES:END -->
