# Watchlists daily briefing walkthrough · 16 December 2026

This is an automated check of the [direct setup guide](../User_Guide/watchlists-quickstart.md) against a local terminal app. Both journeys were rerun in an isolated checkout of PR #4251 rebased onto `dev` at `b492c2dfdb`. The ten frames below come from those runs. The [source manifest](2026-12-16-watchlists-first-briefing/sources.sha256) identifies the files in the isolated Watchlists change set. It also records the guide helper used by the test.

## First result and return

[The journey test](../../Tests/QA/test_watchlists_first_briefing_journey.py) uses [the guide capture helpers](../../scripts/capture_user_guide.py) for profile isolation and waiting. The test starts the real app and records the visible terminal text. Each mode starts in its own temporary profile with first run complete and a configured local model. The driver pastes fixture text into focused inputs. The daily run navigates by keyboard. The interval run clicks the actions and schedule option, uses Tab to focus controls and scrolls click targets into view. The focus ID is recorded above each terminal frame.

| Checkpoint | 08:00 in Los Angeles | Every 24 hours |
|---|---|---|
| First written text at 160×42 | [Read daily](2026-12-16-watchlists-first-briefing/daily-first.txt) | [Read interval](2026-12-16-watchlists-first-briefing/interval-first.txt) |
| Before confirming | [Review fixed time](2026-12-16-watchlists-first-briefing/daily-preview.txt) | [Review interval](2026-12-16-watchlists-first-briefing/interval-preview.txt) |
| Saved schedule | [Daily receipt](2026-12-16-watchlists-first-briefing/daily-saved.txt) | [Interval receipt](2026-12-16-watchlists-first-briefing/interval-saved.txt) |
| Ctrl+7 and Manage briefings at 235×52 | [Second edition](2026-12-16-watchlists-first-briefing/daily-return.txt) | [Second edition](2026-12-16-watchlists-first-briefing/interval-return.txt) |
| Stop at 100×30 | [Turn off daily](2026-12-16-watchlists-first-briefing/daily-stop.txt) | [Turn off interval](2026-12-16-watchlists-first-briefing/interval-stop.txt) |

The feed response and the language model response are scripted. Feed parsing, source membership, generation, citation storage, SQLite, the queue and the scheduled handler are real. Automatic feed polling is off to keep feed arrivals independent of the simulated briefing clock. After the first edition there are no new items, so **Schedule anyway** acknowledges a quiet preview.

The test closes the app and opens a new instance with the same database. A second check collects a new story. The scheduler and handler clocks advance to three minutes past the projected time. The test waits for dispatch to finish, repeats a tick and checks the two written rows and their citations. The scenarios expect two model calls each, one manual and one scheduled. After Off the clock moves two more days and the test verifies the schedule is gone and the feed remains active. The clock injection affects the scheduler only. Screen timestamps outside it use the device clock.

## Recovery during first use

A slow initial read left the empty view without setup actions on two cold launches. **Retry loading** now repeats the local read. In the [timeout and policy tests](../../Tests/UI/test_watchlists_first_source.py), the 100×30 action restored setup without a database write. A policy denial kept its existing recovery and never offered the retry. The journey driver uses the action if the initial read times out. A persistent error still requires fixing the local service.

The [single-feed activation test](../../Tests/Watchlists/test_watchlists_sources_pane.py) reproduced a second problem after the full journeys. A pane that loaded its first row before mounting could show the selected feed without telling the inspector. Explicitly pressing Enter now sends the selected feed even when the highlighted row is unchanged. The membership boxes stay unchanged. The two journey captures predate this inspector fix. The source manifest covers the final checkout.

## Evidence by finding

The numbers follow the [original review](../../.impeccable/critique/2026-12-16T18-45-39Z__screens-watchlists-collections-screen-py-46bbea42.md). Linked test names identify the assertions behind each observation. Focused fixtures cover error states and recovery separately from the two full app journeys.

| ID | Observed outcome | Assertion |
|---|---|---|
| 01 | The empty Read action led to a named list, a saved feed and cited text. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) |
| 02 | Use example feeds and Dismiss were visible and took focus. | [`test_banner_painted_and_cancel_has_no_side_effects`](../../Tests/Watchlists/test_watchlists_demo_banner.py) |
| 03 | A changed schedule invalidated consent. Cancelling produced zero fetches or writes. | [`test_changed_schedule_cannot_redirect_banner_consent`](../../Tests/Watchlists/test_watchlists_demo_banner.py) |
| 04 | Contextual help directs people to Briefings. The empty view offers setup. | [`test_briefings_help_separates_feed_checks_from_scheduled_text`](../../Tests/Watchlists/test_watchlists_collections_screen.py) |
| 05 | One action focused Name despite a delayed mount. Cancel restored focus. | [`test_delayed_source_mount_opens_once_and_cancel_restores_caller`](../../Tests/UI/test_watchlists_first_source.py) |
| 06 | Creating a list during feed entry retained the draft and filed one source. | [`test_inline_destination_retains_draft_and_files_one_source`](../../Tests/UI/test_watchlists_first_source.py) |
| 07 | Filled fields kept labels. An invalid URL took focus and retained the draft. | [`test_filled_labels_and_invalid_address_recovery_leave_schedule_unchanged`](../../Tests/UI/test_watchlists_first_source.py) |
| 08 | Choosing a 24-hour check left briefing timing alone. | [`test_filled_labels_and_invalid_address_recovery_leave_schedule_unchanged`](../../Tests/UI/test_watchlists_first_source.py) |
| 09 | Click and Space changed the same selection. Enter inspected the source. | [`test_source_checkbox_matches_space_and_enter_inspects`](../../Tests/UI/test_watchlists_source_row_click_selects.py) |
| 10 | Bulk options showed current values and accepted keyboard input. | [`test_bulk_options_paint_values_and_accept_keyboard_edits`](../../Tests/Watchlists/test_watchlists_bulk_source_authoring.py) |
| 11 | Mixed import counts matched checked rows after Continue and revisit. | [`test_partial_import_counts_match_checked_rows_on_continue_and_revisit`](../../Tests/Watchlists/test_watchlists_bulk_source_authoring.py) |
| 12 | Check now showed a collected title before the first model request. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) |
| 13 | The chooser linked an existing feed. Returning from Settings kept the chosen scope. | [`test_pick_existing_link_feed_and_restore_guided_settings`](../../Tests/Watchlists/test_first_briefing_setup.py) |
| 14 | Preview showed titles and the seven-day rule without writes. | [`test_preview_shows_current_selection_and_off_survives_last_member_removal`](../../Tests/Watchlists/test_briefing_readiness.py) |
| 15 | Zero members blocked generation and activation. | [`test_empty_membership_cannot_create_an_attempt_or_enable_schedule`](../../Tests/Watchlists/test_briefing_readiness.py) |
| 16 | Missing credentials required provider setup even after a successful reload. | [`test_acknowledged_schedule_with_missing_key_needs_attention`](../../Tests/Tools/test_watchlists_command_service.py) |
| 17 | Reload kept the prior text and diagnosis. Only explicit confirmation generated again. | [`test_failure_survives_reload_and_regeneration_needs_confirmation`](../../Tests/Watchlists/test_watchlists_artifacts_refresh_states.py) |
| 18 | Only written text offered a script. Missing audio support left text available. | [`test_only_written_text_offers_scripts`](../../Tests/Watchlists/test_briefing_reading.py) |
| 19 | The reader showed local time and provider. Details retained precise timing and IDs. Citation return kept the result. | [`test_read_older_text_follow_citation_and_return_by_keyboard`](../../Tests/Watchlists/test_briefing_reading.py) |
| 20 | Both drafts required confirmation. Preview, receipt and reopened projection agreed. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) |
| 21 | Full units and a named zone were visible across sizes. Escape kept a custom interval. | [`test_both_clocks_are_visible_and_escape_keeps_legacy_value`](../../Tests/Watchlists/test_briefing_schedule_dialog.py) |
| 22 | The empty queue still linked to the saved schedule. | [`test_single_daily_schedule_still_reachable_with_empty_queue`](../../Tests/UI/test_scheduled_briefing_summary.py) |
| 23 | Ctrl+7 and Manage briefings reopened the second edition and citation. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) |
| 24 | A quiet attempt refreshed history while retaining the written text and earlier diagnosis. | [`test_quiet_scheduled_run_reloads_visible_history_and_keeps_earlier_diagnosis`](../../Tests/Watchlists/test_watchlists_artifacts_refresh_states.py) |
| 25 | Pausing shared feeds required separate consent. Schedules and memberships survived. | [`test_cancel_pause_and_resume_shared_feed`](../../Tests/UI/test_watchlists_feed_pause.py) |
| 26 | The direct quickstart worked in two disposable profiles. Console remained a separate route. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) |

## Verification scope

Both schedule journeys passed. The 88 [focused cases](2026-12-16-watchlists-first-briefing/cases.txt) passed across the initial run and targeted reruns. They cover the other states in the table, including successful quiet checks, partial imports, missing credentials, disabled scheduling and failed reloads. The [reader checks](../../Tests/Watchlists/test_briefing_reading.py) exercised an older result, long text, a missing citation and a long title. Opening the available citation and pressing **6** restored the result and citation at all three sizes. **Briefing details** shows the UTC coverage start, attempt time, upper item ID and citation IDs. The upper bound is an item ID in storage.

The Console suite passed its six cases, including the isolated HTTP round trip. The two full app routes use different input methods. Pointer evidence includes keyboard focus traversal. No claim is made about a mouse-only route.

## Reproduce

Run from the repository root with the development environment installed. The module commands retain only synthetic rendered frames in the specified output directory. Use a new directory to avoid replacing previous captures.

```sh
.venv/bin/python -m Tests.QA.test_watchlists_first_briefing_journey daily /tmp/watchlists-review
.venv/bin/python -m Tests.QA.test_watchlists_first_briefing_journey interval /tmp/watchlists-review
.venv/bin/python -m pytest -q Tests/QA/test_watchlists_first_briefing_journey.py
xargs .venv/bin/ruff check < Docs/UAT/2026-12-16-watchlists-first-briefing/python-files.txt
xargs .venv/bin/ruff format --check < Docs/UAT/2026-12-16-watchlists-first-briefing/python-files.txt
xargs .venv/bin/python -m pytest -q < Docs/UAT/2026-12-16-watchlists-first-briefing/cases.txt
.venv/bin/python -m pytest -q Tests/Watchlists/test_briefing_reading.py Tests/Watchlists/test_humane_time.py
.venv/bin/python -m pytest -q Tests/QA/test_console_watchlists_workflow_uat.py
```

The optional [Console test](../../Tests/QA/test_console_watchlists_workflow_uat.py) needs a temporary loopback HTTP listener. No live subscriptions, personal profiles or paid models were used.

## Limits

The [four-phase verification record](../superpowers/plans/2026-12-16-watchlists-daily-briefing.md#four-phase-verification) covers the complete pane, screen and inspector modules, focused reruns, startup and size checks. The earlier shared checkout results in that record describe the original verification environment.

No participant study was conducted. These checks cannot establish first-time discoverability, unaided completion time or comprehension. The [participant prompt](../superpowers/specs/2026-12-16-watchlists-daily-briefing-design.md#validation-prompt) remains available for a separate study.
