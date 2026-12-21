---
id: TASK-47540
title: Subscriptions and scheduled-task databases stop the app start when their storage
  is refused
status: Done
assignee:
- '@claude'
created_date: 2026-12-17 14:55
updated_date: 2026-12-19 00:55
labels:
- bug
- backup
- startup
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the #4262 review (TASK-47119, 2026-12-17, dev d7cbd948e2). On a restored (bound) profile whose `[database] subscriptions_db_path` or `scheduled_tasks_db_path` cannot be opened at start, `TldwCli()` fails in its constructor: `_wire_watchlists_and_notifications_services` builds `SubscriptionsDB` (`app_service_wiring.py` ~2611) and `ScheduledTasksDB` (~2711) with no guard, and `app_entry.py` constructs the app outside any handler. Two refusals are known:
- `RecoveryRequired('storage_scope_not_enrolled')`: the path is outside the restored folders.
- `PrivatePathError` (`unsafe_parent`): the path is inside them, but its folder does not exist (`missing_parent` for subscriptions, `missing_directory` for scheduled tasks). Found by the round-2 review probe; it comes from the private-SQLite parent check and probably predates TASK-47119.

Every launch then dies with a traceback before any UI. This is a total lockout, hence priority high. There is no way back inside the app, and editing config.toml by hand does not help: any byte change to a Replace-bound profile's config stops every start (`replacement_identity_unverified`, TASK-47121), and a hand-edited isolated profile stops opening from Restored profiles. The workspaces DB and the notifications DB already degrade at the same point.

TASK-47119 refuses an outside, relative or non-path value written through the app. It does not check that the folder exists; its copy asks for a folder that already exists. A value saved by an older build, or an inside path whose folder is missing, still stops the start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With either path refused at start (outside a bound profile's restored folders, `storage_scope_not_enrolled`, or inside them with a missing folder, `unsafe_parent`), the app starts and the rest of the app works; watchlists or schedules are unavailable, not silently backed by a store that loses what the user creates.
- [x] #2 The user is told which feature is unavailable and how to get it back.
- [x] #3 A child-process start test with a negative control pins each of the two keys, for both refusals (`storage_scope_not_enrolled` and `unsafe_parent`).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Engineering decisions (coordinator, 2026-12-18):
1. Guard both constructions in _wire_watchlists_and_notifications_services the way _wire_workspace_registry_services guards WorkspaceDB: catch at construction, log with the exception, and record a reason code on the app (RecoveryRequired reason, PrivatePathError code, else the class name). No in-memory fallback: AC#1 forbids a store that loses what the user creates.
2. SubscriptionsDB refused: subscriptions_db, local_watchlists_service, the prior-process boundary, both projections and the watchlist/briefing handlers are None. Scheduling keeps running reminders, Dreams and automations (watchlist_projection is optional).
3. ScheduledTasksDB refused: scheduling_service and scheduler_loop are None. Start-up skips the scheduler run and its reconcile/recovery steps.
4. Every direct, unguarded use of these attributes handles None (app.py scheduler start and reconcile, app_feature_glue, app_services registry, app_collections_wiring, app_sqlite_retirement, the later wiring sites, the Watchlists screen's briefing check).
5. Tell the user once the UI is ready: one warning per refused store naming the feature, the reason in plain words and the way back (a path in an existing folder inside the profile folder, set in Settings, then restart; or create the missing folder). The Watchlists and Schedules surfaces show the same text instead of empty content.
6. Child-process start tests on a real isolated restore (the TASK-47119 _SERVICE_ISOLATED shape), for each key and each refusal: the app reaches UI ready, another feature works, the refused feature is unavailable with its reason, and the notice names it. Controls: the same configuration makes the bare DB constructor raise the expected refusal, and a valid path leaves the feature available.
7. User Guide page for the feature updated; size ratchets run.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Approach.** `_wire_watchlists_and_notifications_services` now guards `SubscriptionsDB` and `ScheduledTasksDB` like `_wire_workspace_registry_services` guards WorkspaceDB: catch, `logger.opt(exception=True).warning`, attributes None, reason code on `app.watchlists_storage_unavailable_reason` / `app.schedules_storage_unavailable_reason` (`Utils/storage_unavailable.py::storage_refusal_reason`: RecoveryRequired code, `unsafe_parent:missing_parent|missing_directory`, else class name). No in-memory fallback. Subscriptions refused: `subscriptions_db`, `local_watchlists_service`, boundary, both projections, watchlist/briefing handlers, `watchlist_bundle_service`, operation coordinator and command service are None; Schedules still builds (reminders, Dreams, automations). Scheduled-tasks refused: `scheduling_service` and `scheduler_loop` None; the scheduling block moved verbatim into `_wire_scheduling_service_and_loop` so it is skipped; on_mount reconcile/recovery, scheduler worker start, Dreams and Guardian integration, `apply_briefing_schedules_enabled` and the FTS backfill start skip on None.

**Copy.** Warning per refused store once `_ui_ready` (`_announce_refused_storage`, `severity=warning`, `markup=False`, timeout 30). Outside: "Watchlists is unavailable: its database is outside the folders this restored profile may use. To get Watchlists back, set subscriptions_db_path in Settings > Expert > Advanced Config, under the database section to a file in an existing folder inside this profile's folder, then restart." Missing folder: "...the folder for its database does not exist (<folder>). To get Watchlists back, create that folder, or set <key> in ... then restart." Other codes: generic with the code. Same text for Schedules / scheduled_tasks_db_path. Settings > Storage has NO box for these two keys; Advanced Config (raw TOML) is the only in-app place, so the copy names it.

**Surfaces.** Watchlists screen: a `#watchlists-storage-unavailable` Static (markup off) under the title. Schedules: its existing "Scheduling service unavailable" RecoveryCallout body now carries the reason text (escaped).

**RED evidence.** Tests committed first (2d008789d6). Against unmodified product code (`Tests/Backup_Recovery/test_storage_refusal_start.py -n 4`): 4 failed, 2 passed. Failures are the real refusals in `TldwCli()` (`RecoveryRequired: storage_scope_not_enrolled` for both keys outside; `PrivatePathError: unsafe_parent: missing_parent` / `missing_directory` for the missing folder); the two valid-path controls passed. (`Utils/storage_unavailable.py` was present for the control step.)

**Tests.** `Tests/Backup_Recovery/test_storage_refusal_start.py`: 2 keys x (outside, missing, valid), each on a real isolated restore (`_SERVICE_ISOLATED`), older-build write of the path, then fresh processes: (a) negative control, the bare DB constructor raises the expected refusal (valid: opens); (b) `TldwCli` run_test to `_ui_ready`, boot gate drained, a note saved in ChaChaNotes, the refused service None with reason recorded and the sibling feature still built, exactly one warning naming the feature, and the navigated surface shows the text. GREEN: 6 passed `-n 4` (62 s) and 6 passed serial (157 s).
Also run: Tests/Research/test_app_research_wiring.py, Tests/Scheduling/test_scheduling_service.py, test_briefing_handler.py, Tests/Subscriptions/{test_app_watchlists_db_wiring,test_watchlists_db_instance_and_off_loop,test_watchlists_operation_coordinator}.py, Tests/Dreams/test_track_reconcile.py, Tests/Architecture/{test_module_size_ratchet,test_app_extracted_patch_targets}.py, Tests/Backup_Recovery/test_startup_pending_readmission.py: 539 passed, 4 failed; 3 were the size rows (fixed below), 1 was `test_briefing_handler.py::test_the_real_app_wiring_getter_reads_chachanotes_db_live_not_frozen_at_boot`, which fails identically on origin/dev 9408f19d0d (a sentinel `object()` in `app.chachanotes_db` breaks `_close_main_databases` at unmount; not this change).

**Gates.** Size rows raised by owner waiver (TASK-41630 rule): app.py 5,764 -> 5,776, app_service_wiring.py 3,734 -> 3,828, schedules_workbench.py 5,544 -> 5,554; ratchet file 217 passed. `ruff --select F` clean on changed files. `check_markup_interpolation.py` OK. Diagnostic inventory regenerated (+2 static warnings in app_service_wiring.py, read first); preflight: all checks passed.

**Not done / limits.** No in-process pin of the surface text without a child process (covered inside the child tests). Settings > Storage still has no boxes for these keys (not added). `daily_report_demo_service` still passes a None `subscriptions_db` if its opt-in demo is opened on a refused profile (not exercised). Other keys' refusals (TASK-47122) untouched.

**Review round 1.**
- Item 1 (size row): app_service_wiring.py row set to the measured 3,844 (dev 3,734 -> 3,844, +110) with its waiver comment matching; app.py 5,776 and schedules_workbench.py 5,554 re-checked unchanged. Perf: the pre-import pass pin is 427,838 (+19 over dev's 427,819: schedules +10, watchlists +7, settings +2); the coordinator re-pinned it and reformatted the Settings note onto its own lines (an earlier draft of mine squeezed it onto one long line to stay line-neutral, which was wrong). The coordinator's lazy import was kept.
- Item 2 (command service under a refused scheduler): `_wire_watchlists_command_service` now builds the service whenever the coordinator exists. `WatchlistsCommandService` already treats "no scheduler" as a clean state (`scheduler_running` False, no reload requested), but that would have saved a cadence and reported ok, so it gained an optional `schedules_unavailable` callable: `set_briefing_schedule` returns `feature_unavailable` with the Schedules copy before writing anything. Tests: `Tests/Subscriptions/test_storage_refusal_degrade.py` (cadence refused and nothing written, source creation still ok, available store unaffected) and the child-process test now asserts the command service exists, and its cadence request reports "Schedules is unavailable", when scheduled tasks are refused (and is absent when subscriptions are).
- Item 4 (Settings gate): `apply_briefing_schedules_enabled` raises `StorageUnavailableError` on a refused store instead of returning None; Settings' existing "saved to disk ... not active in this run" status now appends `app.storage_unavailable_note()` (the storage copy). Test: `test_settings_schedules_gate_says_a_refused_store_is_not_live`, plus a unit test of the raise.
- Item 6 (tool service): `WatchlistsToolService._database()` returns the clean non-retryable `feature_unavailable` for RecoveryRequired/PrivatePathError (`is_storage_refusal`); other faults still fail loudly. Tests for both refusals and the unrelated fault. The MCP lazy resolver needed no change (the exception propagates to `_database()`). The result carries the generic unavailable message, not the storage copy.
- Item 7 + nits: missing-folder and generic copy no longer say "inside this profile's folder" (only the outside case does); comma after "database section" in both; `key:` docstring fixed; watchlists.md says "above the list".
- Items 3 and 5: no change, as decided.
Results: new/changed tests 13 passed serial (160 s); the broader run (new tests, size ratchet, three perf ratchets, tool/command service and local tool provider suites) 752 passed at `-n 4`; the Settings gate tests 5 passed; ruff F clean; check_markup_interpolation OK; preflight all passed.

**Review round 2.**
- Item 1: `_write_briefing_cadence` shows the command's `feature_unavailable` message (the Schedules copy, `markup=False`) instead of "Could not save the schedule. Nothing changed."; test drives the real method with a stub screen.
- Item 2: with Schedules refused, `set_briefing_schedule` lets `cadence: off` through (it only clears a stored cadence) and still refuses any request that sets or changes an active cadence, including those carrying `preset_id` or `selection_mode`; both directions tested.
- Item 3: the round-1 note above is corrected.
- Item 4: the `valid` child-process case asserts the cadence answer is not the Schedules-unavailable refusal (no watchlist 1 exists, so a working store answers with its own not-found/storage message).
- Measured: pre-import pass 427,845 LOC, +7 over the 427,838 pin, all in `watchlists_collections` (the screen's cadence-refusal message; the command service is not in the pass). The coordinator re-pinned it at the measurement under the "Re-pin per PR" decision: +26 over dev 427,819 (schedules +10, watchlists_collections +14, settings +2), still 554 modules. app_service_wiring.py row 3,850 (+6, the Raises docstring).
- Item 5: the generic copy now says the file may be damaged and to restore it from a backup or choose another file. Item 6: `is_storage_refusal`'s docstring says the breadth is deliberate. Nits: `Path` import in the degrade test; `Raises` entry on `apply_briefing_schedules_enabled`.

**Review round 3.** No Critical or Important findings. Minor: the generic copy said only "may be damaged", but that branch also covers refusals that are not damage (other recovery codes, path statuses, permission errors), so it now says "may be damaged or unreadable". Nit: `is_storage_refusal`'s docstring closes on its own line.

**Rebase onto dev d0ba78b6bb (2026-12-19 UTC).** #4251 (TASK-47560, daily briefings) and TASK-47119 had changed the same code.
- `app_service_wiring.py`: the guarded wiring is kept, with dev's `coerce_bool_setting` on the briefing gate read. `apply_briefing_schedules_enabled` raises `StorageUnavailableError` before dev's live-re-enable handler creation. Dev's `_new_briefing_handler()` and the command service's `get_briefing_schedule` arrived unchanged; both run only when the subscriptions store opened.
- Dev replaced `_write_briefing_cadence` with `UI/Watchlists_Modules/briefing_schedule_dialog.py`, so the round-2 screen message moved there. `_save` shows the Schedules copy, escaped, only for a non-retryable `feature_unavailable`. A plain write failure is also `feature_unavailable`, but `retryable: True`, and it keeps "Could not save the schedule."
- The command service's Schedules guard now keys on the cadence name (`!= "off"`), not the numeric value. Dev's new `daily_local` cadence has no numeric value, and the old check would have let it write while Schedules was refused. Tested.
- Pre-import pass: dev now measures 427,739 (under its own 427,830 pin), and this branch 427,758 (+19: `settings` +2, `schedules` +10, `watchlists_collections` +7; 557 modules both). It fits dev's pin, so the earlier re-pins (427,836 / 427,838 / 427,845) are dropped and the pin file is dev's.
- Size rows, measured: `app_service_wiring.py` 3,851 (+117 over dev's 3,734), `settings_screen.py` 35,048 (+2 over dev's 35,046 row, the refused-gate status note), both raised under the TASK-41630 rule. `app.py` 5,776, `schedules_workbench.py` 5,554 and `watchlists_collections_screen.py` 14,227 are at their rows.

**Review round 4 (whole PR after the rebase).** No Critical or Important findings; every new #4251 path on a refused store is guarded or unreachable. Minor: the dialog escaped text for a `markup=False` Static, so a `[` in a folder name showed a backslash. The escape is dropped, and the test now asserts the exact copy, `[x]` included. Minor: the retryable branch had no control. A new test runs a failed write (retryable `feature_unavailable`) and asserts it keeps "Could not save the schedule." Nit: with Schedules refused, the preview said timing would be saved for when the scheduler runs. It now shows the Schedules copy (`_schedules_refused`, unit-tested).

**Review round 5.** No Critical or Important findings. Minor: the preview line had no dialog-level test. `test_preview_names_a_refused_schedules_store` (in `Tests/Watchlists/test_briefing_schedule_dialog.py`) opens the real dialog with the scheduler stopped. With Schedules refused, the preview names the refusal; without, it keeps "Scheduler stopped". Negative control: with the lookup switched off, the refused case fails. Nit: `_schedules_refused` returns only a string, so a non-string answer (e.g. a mocked app) cannot break the preview.

**Rebase onto dev 347ab20d08 (2026-12-19).** The queue evicted the PR on a conflict in the size ratchet: #4291 (TASK-47840) had raised the schedules workbench row to 5,636, and dev had lowered the Watchlists collections row to 14,220. This PR's 10 and 7 lines make them 5,646 and 14,227, measured. Nothing else changed.

Pre-import pin after the rebase onto dev 347ab20d08: the earlier re-pin (427,845) was lost to dev's pin in a rebase conflict, so it is re-measured as paired arms: dev 347ab20d08 427,829 -> head 427,848 (+19: schedules +10, watchlists_collections +7, settings +2). The verify's four Settings hub reds (`test_settings_storage_check_reports_invalid_config_path`, `test_settings_config_path_validates_env_override`, `test_field_search_surfaces_category_and_names_the_field`, `test_search_ambiguous_theme_disambiguates_with_scope`) also fail on dev, and #4282 clears them.
**Rebase onto dev 25b29cdea8 (2026-12-20).** The queue evicted the PR on a conflict in the pre-import pin. #4151 moved runtime imports off the boot path, so dev now measures 422,894 against its 428,555 pin, and this branch 422,913 (+19: schedules +10, watchlists_collections +7, settings +2; 547 modules both). That fits dev's pin, so the PR no longer re-pins: dev's pin was kept at each conflict and the earlier re-pin commits now carry only their notes. The five size rows still match the measured files.

**Rebases onto dev d926f130a7, e01a0c4de7 and a67d951e7c (2026-12-20).** #4140 (portable sync) raised the app, app_service_wiring and settings_screen rows to its own sizes, so those three conflicted. Each row was re-measured on the rebased files, with dev's comment kept and a new one added: app.py 5,778 (dev 5,766, +12), app_service_wiring.py 3,837 (dev 3,720, +117), settings_screen.py 35,139 (dev 35,137, +2). The watchlists_collections and schedules_workbench rows did not change. #4303 touched none of these files. #4282 changed one line of settings_screen.py without changing its size; the size ratchet gives 221 passed on a67d951e7c.
- Verified on d926f130a7: preflight, `ruff --select F`, `Tests/CI` (2,510), the size ratchets (246) and the perf ratchets pass.
- `Tests/UI/test_settings_configuration_hub.py` failed 34 times under load (75-120), then 7 times (459 passed) run alone. Run serially, 4 of those 7 still failed, and they failed on dev e01a0c4de7 too: the two config-path checks and the two field-search tests. #4282 fixed them on dev, and after the rebase onto a67d951e7c all four pass.

**Rebase onto dev ab2772b7c2 (2026-12-21).** The queue evicted the PR on a conflict in the app.py size row: #4085 raised it to 5,768. This PR's 12 lines make it 5,780, measured. The other four rows did not move.
- Verified on e5e4419746: preflight, the three size-ratchet files, the pre-import payload budget, the UI-ready census and this PR's tests (327 passed). Rebasing on past #4218 changed none of this PR's files.
- Three `test_settings_configuration_hub.py` Library RAG tests fail at teardown here, both on this branch and on a clean dev ab2772b7c2: a worker thread is still running when the test ends. They are in the UI PR gate and pass in CI. This machine's venv has torch, sentence-transformers and flashrank, which CI's does not.
<!-- SECTION:NOTES:END -->
