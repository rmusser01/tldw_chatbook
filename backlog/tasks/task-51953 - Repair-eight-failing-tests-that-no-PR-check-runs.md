---
id: TASK-51953
title: Repair eight failing tests that no PR check runs
status: Done
assignee:
- '@claude'
created_date: 2026-12-27 08:20
updated_date: 2026-12-27 11:27
labels:
- test-debt
- console
- watchlists
priority: medium
references:
- tldw_chatbook/DB/chachanotes_history.py
- Tests/UI/test_console_provider_apply_defaults_flow.py
- Tests/Backup_Recovery/test_remaining_sqlite_participant_lifetimes.py
- Tests/TTS/test_profile_materializer_maintenance.py
- Tests/UI/test_settings_permission_summary_journeys.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Eight tests fail on `dev`. No PR check runs them, so nobody sees it. They were found on 2026-12-26 while testing PR 4524, which does not cause them. A test that keeps failing no longer protects what it was written for, and a real product fault can hide among such tests. For each one, find out whether the product or the test is wrong, and repair that side.

TASK-32743 lists four of them (the Console handoff tests) as failures that need their own task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All eight tests pass on a branch from the current `dev`
- [x] #2 The notes say for each of the eight whether the product or the test was wrong, and why
- [x] #3 The site-settings service opens a new file, opens it again, and opens a file that already held its table; a database with any other unknown object is still refused
- [x] #4 No assertion is dropped or loosened, and each repaired test still fails when what it protects is broken
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the eight on a clean copy of `dev` and record each failure.
2. Trace each failure to the commit that caused it, and compare with what the running app does.
3. Repair the side that is wrong with the smallest change.
4. Break what each repaired test protects, in a throw-away copy, and see it fail.
5. Run the neighbours of the one product change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
For six of the eight the test was wrong. For the two site-setup tests the product was wrong. Checked on macOS on 2026-12-27: the failures on `dev` e78891a8fa, the final runs on 775ee6d037.

| Test | Wrong side | Cause | Repair |
|---|---|---|---|
| `test_apply_closes_and_changes_only_later_send_context[mouse]`, `[keyboard]`, `test_vllm_console_handoff_replaces_only_active_session_without_config_write` | Test | They called the screen's settings builder directly. Since 11d71e5db5 the app reads a turn's authority on a worker first, and `authority_for` refuses a direct read when a Console runtime exists. | They go through the app's own `_capture_console_configuration_async`, as `Tests/ProductionApp/test_provider_selection_ownership.py` already does. The app uses it for queued prompts and for a send that the quicker hand-over declines. It refuses an in-memory database, so these three tests get a database file. |
| `test_existing_chat_action_routes_ignore_later_new_chat_default` | Test | It wrote a question and a failed reply into the chat by hand and saved neither. Retry then creates the conversation, and Continue cannot attach its mix-in record (7970fbcada) to a question that is not in it. In the app, a failed send saves both rows and their record. | The failed reply now comes from a real failed send. The check of the four routes is unchanged. |
| `test_site_setup_source_refuses_paused_schema_before_allocation`, `test_site_setup_does_not_borrow_core_native_authority` | Product | `SiteConfigManager` creates its one table in the file it is given and then opens `CharactersRAGDB` on it. The exact catalog check of PR 4140 (15616628ee) knew the ChaChaNotes schema alone and together with the whole Subscriptions schema, but not together with this one table. | `installed_history` leaves that table and its index, by name, out of the first comparison. ADR-401 already asks to recognise the supported variants. |
| `test_native_allocation_outcomes_are_distinct[rejected-traversal]` | Test | It simulated a refused open with a missing name. On "missing", the folder walk tries to create the folder. Since 827b622638 it accepts that the folder already exists and opens it again, so the call succeeded. | The refused open now uses a name longer than a file system allows. |
| `test_latest_permission_summary_edit_survives_a_held_write` | Test | `_settle` joined all workers, including the page's prompt count, a worker since e017592b44 that every save restarts (`exclusive=True`). Textual then raises `WorkerCancelled` in the waiter. | `_join_saves` joins every worker but that count. |

**Users.** Nobody was affected by the product fault. The app gives `SiteConfigManager` only the subscriptions database, whose full schema the check knows. That file opened before and after the change.

**Still refused.** With the site table allowed, nine other deviations of the same file are still refused: an unknown table, one table of the subscriptions database, an extra index or trigger on a core table, an extra index or trigger on the site table, a missing index, the site table under another name, and a wrong version number. A new case in `test_mixed_or_unknown_history_is_refused_before_mutation` keeps the trigger on the site table refused. My first filter left out everything attached to the table and let that trigger through; the review found it.

**Continue after a Retry** works in the running app, also after a failed send. The check found another fault: after a send that was refused (for example because the model server is down), Continue on an earlier reply fails with "Mix-in attempt could not be saved; response was not sent." It is not repaired here.

**Tests.** On `dev`, seven of the eight fail every time and the settings test now and then. With the prompt count slowed down by 1.5 s its old version fails in 3 of 6 cases, the new one in none. On the branch all eight pass. Five more tests, in `Tests/Subscriptions/test_site_config_manager.py`, failed on `dev` for the same product reason and pass now.

- Neighbours: the whole Console flow file (41 passed), the whole schema-history and site-settings files (28 passed) and the four other repaired tests (9 cases, all passed) on the final state; before the last rebase, with the same code, the whole participant, site-settings, TTS and permission-summary files (186 passed, 2 failed, see below).
- Planted faults, in a scratch copy: a turn that follows the new-chat defaults (in the screen, and in the controller), a refused open that stays counted as unfinished, a Settings page that drops a choice made during a write, and my first, wider schema filter. Each made its tests fail.
- Two neighbours fail now and then on a busy Mac, in steps this change does not touch. `test_native_allocation_outcomes_are_distinct[rejected-sweep]` failed in 2 of 7 runs: the helper `_probe` gives another process 0.15 s to get in, and that process took 0.19 to 0.45 s without meeting a taken lock, with dev's version of the test as well. `test_permission_summary_failure_retains_values_and_keyboard_retry[size0-screen]` failed once: it checked the Retry button before the page had scrolled to it. Between this change and that check the test waits for every worker again, as on `dev`, so the change cannot reach it.
- Not run on Linux. The PR checks run one of the eight (`rejected-traversal`) and the new schema case.

**Files.** `tldw_chatbook/DB/chachanotes_history.py`, `Tests/DB/test_chachanotes_history_convergence.py`, `Tests/UI/test_console_provider_apply_defaults_flow.py`, `Tests/TTS/test_profile_materializer_maintenance.py`, `Tests/UI/test_settings_permission_summary_journeys.py`, `Docs/Architecture/database-layer.md`.
<!-- SECTION:NOTES:END -->
