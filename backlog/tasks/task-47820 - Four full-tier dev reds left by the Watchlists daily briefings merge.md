---
id: TASK-47820
title: Four full-tier dev reds left by the Watchlists daily briefings merge
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 00:54'
updated_date: '2026-12-19 01:24'
labels:
  - ci
  - dev-red
  - watchlists
dependencies: []
priority: high
references:
  - tldw_chatbook/UI/Watchlists_Modules/briefing_schedule_dialog.py
  - tldw_chatbook/DB/Subscriptions_DB.py
  - tldw_chatbook/Utils/daily_time.py
  - tldw_chatbook/Scheduling/models.py
  - Tests/Architecture/test_guarded_modal_quit_census.py
  - Tests/Architecture/test_layer_direction.py
  - Tests/Architecture/test_timer_path_static_update_inventory.py
  - Tests/Architecture/app_lookup_census.tsv
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4251 (Watchlists daily briefings, TASK-47560) merged into dev as d0ba78b6bb on 2026-12-18 at 23:56Z. Its own run used the light CI tier, which skips these tests. On d0ba78b6bb alone, four Tests/Architecture tests fail. Every full-tier PR, Roleplay frame B3 (#3981) among them, fails on them in required lanes. A sweep of Tests/Architecture and Tests/CI on d0ba78b6bb found exactly these four (4 failed, 4,132 passed). No open PR fixes them.

1. `test_guarded_modal_quit_census.py::test_every_guarded_modal_close_has_a_ctrl_q_decision`. The Watchlists briefing schedule dialog refuses Escape while its save is in flight, but nothing decides what Ctrl+Q does there. Ctrl+Q is a priority binding, so it quits straight past the save. This bug exists on dev, and this change fixes it.
2. `test_layer_direction.py::test_no_new_upward_import`. `DB/Subscriptions_DB.py` imports two Scheduling services lazily: `BriefingNotDue` from `briefing_projection` and `validate_daily_time` from `briefing_clock`. Both are DB → domain-service imports that the layer map forbids. They exist on dev, and this change removes both.
3. `test_timer_path_static_update_inventory.py::test_no_timer_path_update_defaults_to_layout_true`. `BriefingSummary._load` updates its summary from the Schedules workbench's 60 s timer with the default `layout=True`, and no census row records why. The site is unclassified on dev, and this change classifies it.
4. `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]`. #4251 raised the UI count of literal app lookups from 1,306 to 1,312, and the pin was not raised with it. The red exists on dev, and this change pins the measured count.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Ctrl+Q while a briefing schedule is being saved says the schedule is still being saved and stays; a repeated Ctrl+Q asks before quitting; with no save running, Ctrl+Q quits; the quit census records the decision.
- [x] #2 The Subscriptions DB imports no Scheduling service, the layer allowlist is unchanged, and existing importers of `BriefingNotDue` and `validate_daily_time` keep working, catching the store's own raise.
- [x] #3 The briefing summary's timer-path update has a census row that states truthfully why its reflow is needed and how often it runs.
- [x] #4 The UI app-lookup pin equals dev's measured count, and the task notes name the #4251 sites behind the increase.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read each red's message and test code, and follow the fix each gate prescribes.
2. Schedule dialog: add a `confirm_quit` that uses `refuse_quit_while_working` while saving, following BulkSourcesModal and the fork dialog. Add a CONFIRM_QUIT census row and a mounted real-app Ctrl+Q test, then mutation-check it.
3. Layer direction: move the two names the DB needs into layers it may import, and re-export them from their old modules.
4. Timer path: measure whether the summary's height can change, then classify the site.
5. Lookup census: diff per-file counts across the merge to name the new sites, then pin the measured count.
6. Run the four tests, Tests/Architecture and Tests/CI whole, every test file that imports a changed module, Tests/Watchlists and Tests/Scheduling, and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
1. **Ctrl+Q over the schedule save (`briefing_schedule_dialog.py`).**
   - `confirm_quit` returns True when no save runs. Escape drops the unsaved draft without asking, so quitting loses nothing Escape would keep. While `saving` is set, it returns `refuse_quit_while_working(self, "The briefing schedule is still being saved.")`, the same pattern BulkSourcesModal and the fork dialog use.
   - The save's `finally` calls `forget_quit_refusal`, like the other retryable saves (reasoning prefill, portrait regions). A retry after a failed save therefore gets its own first "still working" notice.
   - The post-save close now uses `dismiss_safe_once_when_on_top`. The fix itself made this needed: from the second Ctrl+Q on, "Quit while still working?" covers the dialog. A save that landed under that question had its close refused, so after Wait the dialog sat over the saved schedule with a stale "Review again" notice. It now closes once Wait uncovers it, as the fork dialog and the other operation modals do. `quit_while_working.py`'s docstring lists both behaviours, so the dialog is added to both lists.
   - The census gets a `CONFIRM_QUIT` row for `BriefingScheduleDialog._perform_safe_cancel`.
2. **Layer direction.** `BriefingNotDue` moves to `Scheduling/models.py`, a domain model module, which the layer map lets DB import. Model modules already hold such exceptions (`Workflows/models.py`, `Chat/console_chat_models.py`). `validate_daily_time` moves unchanged to a new kernel module, `Utils/daily_time.py`, because it is pure stdlib civil-time validation.
   - `briefing_projection` and `briefing_clock` import the names back, so their public names are the same objects. Existing importers (`briefing_handler`, `briefing_service`, the dialog, the Tools command service, the tests) are untouched.
   - The allowlist is unchanged. `Subscriptions_DB.py` shrank by 2 lines (a one-line import replaces a wrapped one), so its size-ratchet row moves from 6,996 to 6,994.
   - `BriefingNotDue`'s `__module__` is now `tldw_chatbook.Scheduling.models`. Nothing reads it.
   - Neither move adds a module to the ui-ready census. `Scheduling.models` is already resident at boot, and `briefing_clock`, the only importer of `Utils.daily_time` apart from a lazy DB path, is not resident at ui-ready.
3. **Timer path.** Classified NEEDS-LAYOUT, not `layout=False`, because the summary's height really changes. A throwaway probe on the real Schedules workbench with the app stylesheets measured the summary at 80x24: 44 columns wide, 2 rows with " · Scheduler stopped" and 1 row without. At 100x30 and 160x42 both fit on one row.
   - The update is not equality-gated, so it lays out on every tick. That tick is `NEXT_RUN_REFRESH_SECONDS` (60 s), runs only while the workbench is the top screen (paused on suspend), and is skipped while the chooser is open or a load is pending. That is at most one reflow a minute. The row says so.
4. **Lookup census.** The UI row moves from 1,306 to 1,312, dev's measured count, under the owner rule "expand limits, never contort code" (precedents e5d8477143, 1,281 -> 1,282, and b07d1a1fa1, 1,282 -> 1,284, which re-pinned UI at dev's measured count). This change adds no app lookup.
   - A per-file run of the census scan on d0ba78b6bb^1 and on d0ba78b6bb shows +8 and −2. Added sites:
     - `UI/Screens/scheduling/briefing_summary.py`, +4: `subscriptions_db` at lines 96, 120 and 184, `scheduler_loop` at line 126.
     - `UI/Watchlists_Modules/daily_brief_banner.py`, +2: `daily_report_demo_service` at lines 70 and 106. The lookup moved here from `watchlists_collections_screen.py`.
     - `UI/Watchlists_Modules/briefing_schedule_dialog.py:87`, +1: `scheduler_loop`.
     - `UI/Watchlists_Modules/feed_checks.py:68`, +1: `scheduler_loop`.
   - Removed sites: `watchlists_collections_screen.py`, −1 (`daily_report_demo_service`, moved to the banner), and `settings_screen.py`, −1 (`getattr(self.app, "app_config")` became `self.app.app_config`).

**Tests added, each mutation-checked (restored with Edit).**
- `Tests/Watchlists/test_briefing_schedule_dialog.py::test_ctrl_q_waits_for_a_schedule_save_and_quits_when_none_runs` runs the real TldwCli and presses the real key. During each of two held saves, Ctrl+Q stays with one "still working" notice, and Escape is refused. Once no save runs, Ctrl+Q quits.
- `...::test_a_schedule_saved_under_the_quit_question_closes_after_wait`: a save that lands under "Quit while still working?" leaves the question up. Wait then closes the dialog, back to Watchlists, with nothing quit.
- `Tests/Scheduling/test_briefing_occurrence_claim.py::test_a_slot_taken_after_the_check_raises_the_not_due_the_handler_catches`: the store's own lost-slot raise is the `BriefingNotDue` that `briefing_projection` exports.
- Mutation results:
  - M1 removes `confirm_quit`: both Ctrl+Q tests fail ("Ctrl+Q quit straight past BriefingScheduleDialog"), and so does the census hook test.
  - M2 reverts to `dismiss_safe_once`: the Wait test fails ("timed out waiting for the saved schedule dialog to close").
  - M3 drops `forget_quit_refusal`: the first test fails on the second save, where the question shows instead of the notice.
  - M4 defines a separate `BriefingNotDue` in `briefing_projection`: only the new claim test fails. The 19 existing claim tests pass, so before this test, nothing pinned that identity.
- **Harness note.** In the real app, `_wire_watchlists_command_service` binds `subscriptions_db.set_watchlist_briefing_settings` once, at mount. A write hold must therefore be installed before `run_test`.
- **Harness note.** Setting `active_section` before the boot navigation lands was reset to Items in 2 of 4 concurrent runs. The helper now waits for the Items section first; after that change, 10 of 10 concurrent runs passed.

**Evidence.** Each run is plain pytest with an isolated profile, on d0ba78b6bb plus this branch.
- The four red node ids: 4 passed.
- Tests/Architecture, Tests/CI and `test_screen_preimport_payload_budget.py`: 4,136 passed, 7 skipped. Dev measured 4 failed, 4,132 passed, 7 skipped.
- The three new-test files: 50 passed.
- Tests/Watchlists, Tests/Scheduling and the 107 other test files that import a changed module (`-n 6`): 126 failed, 6,380 passed.
  - 125 of those failures also fail on a `git archive` export of d0ba78b6bb. They also fail on d0ba78b6bb with the same selection in this environment, so they are not caused by this change, and this change does not fix them. 72 of them are `RecoveryRequired: raw_source_selection_changed`, the known artefact of running a subset of files under a per-test profile (see `Tests/UI/test_modal_quit_in_flight_hooks.py`), not dev reds. The rest were not checked against CI (examples: `SchedulerLoop._maintenance_tasks`, `UNIQUE constraint failed: briefings.watchlist_id`).
  - The other one, `test_schedules_workbench.py::test_duplicate_button_creates_a_disambiguated_local_copy_via_the_service`, was a load flake: it passes alone 3 of 3 times, and its file passes 182 of 182.
- Preflight passes.
- The real-app harness traps above are recorded in `backlog/docs/lessons-testing-evidence.md`.
- Known edge, new with this change and not fixed here: `_save` stops if the dialog is not on top when it gets the write lock. If that lock is busy and two quick Ctrl+Q presses put "Quit while still working?" up first, the save ends with "Watchlist changed. Go back and reopen the schedule." Nothing is written, so it is safe, but the copy is wrong. On dev Ctrl+Q simply quit, so this state could not occur there.

All four reds exist on dev, and this change fixes them.
<!-- SECTION:NOTES:END -->
