---
id: TASK-47810
title: Fix the four Architecture reds PR 4251 left on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 00:44'
updated_date: '2026-12-19 02:05'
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

**Red before / green after.** At base, the 4 Architecture files gave 4 failed and 96 passed (the four named tests).
Each new test failed on its assertion before its fix: "DID NOT RAISE BriefingNotDue" under a no-op `refuse()`
mutant, "Ctrl+Q quit straight past BriefingScheduleDialog...", and an unchanged tick that wrote the summary line.

**Verification on head (2026-12-19).** Whole `Tests/Architecture`, serial in CI mode: 1637 passed, 5 skipped. Boot
ratchets plus the preimport payload budget: 23 passed. Preflight, `ruff --select F` (package) and `ruff_gate`: green.
`Tests/Scheduling`: 1170 passed, 8 failed. All 8 also fail at dev and at #4251's first parent (`_maintenance_tasks`
AttributeError, heartbeat). In the Subscriptions DB, Watchlists and Schedules UI files: 2008 passed, 379 failed.
374 of those fail identically at dev base, 279 of them the local `RecoveryRequired: raw_source_selection_changed`
trap. The other 5 nodes, rerun 3 rounds on head and base, fail in both (load-timing flakes).
`test_committing_edit_on_a_server_owned_row_persists_under_its_own_owner` failed in 4 of 12 base runs.

**Size rows.** `Subscriptions_DB.py` 6996 -> 6992. `schedules_workbench.py` 5544 -> 5547 (the accessor; owner rule
2026-10-04). `watchlists_collections_screen.py` 14227 -> 14220 (dev's exact size).

**Lane entries needed.** `Tests/UI/test_app_quit_in_flight_modals.py::test_ctrl_q_waits_for_a_briefing_schedule_being_saved`,
`Tests/UI/test_scheduled_briefing_summary.py::test_an_unchanged_tick_leaves_the_summary_line_alone`.

**Follow-up (not done).** The dialog's `_save` ends with `dismiss_safe_once(None)`, which refuses while "Quit while
still working?" covers the dialog. A save that finishes under that question therefore leaves the dialog open after
Wait. Sibling modals use `dismiss_safe_once_when_on_top` (TASK-33622.15); the switch needs its own test.

**Files.** New `tldw_chatbook/DB/briefing_daily_time.py`. Changed `DB/Subscriptions_DB.py`,
`Scheduling/services/briefing_clock.py`, `Scheduling/services/briefing_projection.py`,
`UI/Screens/scheduling/{briefing_summary,schedules_workbench}.py`, `UI/Screens/watchlists_collections_screen.py`,
`UI/Watchlists_Modules/{briefing_schedule_dialog,daily_brief_banner,feed_checks}.py`,
`Widgets/quit_while_working.py` (docstring), `Docs/User_Guide/watchlists.md`, and the Architecture/UI/Scheduling
tests named above.
<!-- SECTION:NOTES:END -->
