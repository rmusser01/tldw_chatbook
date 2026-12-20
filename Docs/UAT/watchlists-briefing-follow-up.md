# Watchlists first briefing verification · 19 December 2026

**TASK-47950 · Phase 4.** Tested the four-phase changes in a dedicated checkout based on `b2b8d24ce4d602b872b69cd7fbe62eac6d72038a`. The [original observations](2026-12-19-watchlists-review.html) describe the starting point. The [follow-up plan](../superpowers/plans/2026-12-19-watchlists-briefing-follow-up.md) records the changes and earlier checks.

## What a reader can verify

- **What was saved?** One covered story produces a [saved first edition with a citation](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#first-edition). Zero remaining stories does not erase it. Done confirms the saved result.
- **What runs next?** Compare the [08:00 local receipt](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#saved-schedule) with the [elapsed 24-hour receipt](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#saved-schedule). Both need an open app. A rolling interval without an earlier attempt can spend quota as soon as it is confirmed.
- **Where will fresh material come from?** Both receipts show that checks are off and give a manual route. With checks on, a [separate polling run](2026-12-19-watchlists-follow-up/journeys/poll.txt) picked up City update 2 without requesting a summary.

## Eight journeys and one polling control

The [journey driver](../../Tests/QA/test_watchlists_first_briefing_journey.py) starts the production Textual application with a disposable local profile, prior general onboarding and a configured example model. Each case uses its own SQLite data. Pilot sends keys, pastes, mouse clicks and wheel events. Pointer runs also use the keyboard for navigation shortcuts and, where needed, zone search. Control IDs guide the driver. It does not force focus or call a scroll method. Each linked frame includes the terminal size and focus ID. The JSON files contain control traces, provider calls, feed counts, dispatched messages and final state.

| Clock | First decision | Input | Confirm and save | Read and return | Stop and verify |
|---|---|---|---|---|---|
| 08:00 Los Angeles | Generate once | Keys | [Review](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys-proof.json) |
| 08:00 Los Angeles | Generate once | Pointer | [Review](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/daily-manual-click-proof.json) |
| 08:00 Los Angeles | Schedule first | Keys | [Review](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys-proof.json) |
| 08:00 Los Angeles | Schedule first | Pointer | [Review](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/daily-schedule-click-proof.json) |
| Every 24 hours | Generate once | Keys | [Review](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/interval-manual-keys-proof.json) |
| Every 24 hours | Generate once | Pointer | [Review](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/interval-manual-click-proof.json) |
| Every 24 hours | Schedule first | Keys | [Review](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys-proof.json) |
| Every 24 hours | Schedule first | Pointer | [Review](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#schedule-review) · [Saved](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#saved-schedule) | [First](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#first-edition) · [Second](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#second-edition) | [Off review](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#stop-confirmation) · [Trace](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click-proof.json) |

All eight cases started at 160×42. Before confirmation, no schedule was stored. Writing first used one model call and left the list Off. Scheduling first used zero calls at review. The driver compared the saved clock with the reviewed values, then compared the due instant derived from the stored anchor with the real scheduler projection after restart at 235×52.

- For fixed schedule-first the first text arrived on the future local slot. For rolling schedule-first it arrived immediately after confirmation. Replaying the next due attempt without a fresh item produced a single quiet row and the **No new items** notification. The rolling receipt uses the anchor established by the first run.
- The eight cases disabled automatic checks. The driver explicitly requested the second check through the application coordinator. Each case ended with exactly two feed fetches, two model calls, two cited texts covering item IDs 2 and 1 in reverse chronological order, and no duplicate on a repeated tick. Only rolling schedule-first had the additional empty row.
- Ctrl+5 reopened the first scheduled edition in schedule-first cases. Ctrl+7 → Manage briefings reopened the second edition in all eight. At 100×30, confirming Turn off briefing removed the schedule. Advancing another two days left the same rows, membership, active feed and model call count.
- A separate two-list run started with Archive and Morning Brief. From All sources → Briefings, the driver clicked the second list, added a feed, generated once and scheduled 08:00 delivery. After restart it read the second edition and stopped delivery. Archive retained its initial schedule settings and had no feeds or briefing rows.
- The separate polling control explicitly checked once, then advanced to the feed job's own due time. The real polling coordinator fetched the next fixture item. No briefing row or model call appeared. The [readiness cases](../../Tests/Watchlists/test_briefing_readiness.py) separately cover unavailable, mixed, paused, failed and quiet inputs.

**Boundaries.** Feed HTTP and model responses are synthetic. The tests advance scheduling and job admission clocks, observe application dispatch and inspect durable rows. They do not establish external delivery, background operation while closed, overnight reliability, actual billing, provider availability or participant comprehension. The projected clock can be ahead of the wall clock shown elsewhere in a frame. Input counts measure these paths, not the minimum possible number of actions.

## Focus and painted cells

[Size driver](../../Tests/QA/test_watchlists_briefing_sizes.py) · [80×24](2026-12-19-watchlists-follow-up/sizes/80x24.txt) · [100×30](2026-12-19-watchlists-follow-up/sizes/100x30.txt) · [120×36](2026-12-19-watchlists-follow-up/sizes/120x36.txt) · [160×42](2026-12-19-watchlists-follow-up/sizes/160x42.txt) · [235×52](2026-12-19-watchlists-follow-up/sizes/235x52.txt)

Each cold start includes an empty profile, F1 and Escape, a list named Morning Brief, an invalid then corrected URL, feed entry, review, first text, citation, Back, activation and stopping. At key decisions the terminal resizes to the previous size in the series, wrapping from 80×24 to 235×52, and returns. The driver checks the focused control's own painted cells and surrounding text. It records the first two frames and rechecks the third. At 235×52 Back dismissed an unchanged Off draft on the first pass. The second pass confirmed 08:00 and then stopped it, as at every other size. An input can scroll horizontally at the end of a line. The check compares the complete stored URL and its visible host and path.

| Transition at 80×24 | [Earlier forward Tabs](2026-12-19-watchlists-review.html#index) | Current forward Tabs |
|---|---:|---:|
| Ctrl+5 → Set up a daily briefing | 26 | 0 |
| Save name → Add feed | 20 | 0 |
| URL → Create | 7, off screen | 7, visible |
| Save feed → Check now | 22 | 0 |
| Preview → Generate once | 5 | 1 |
| Write → Open latest | 2 | 0 |
| Citation → Schedule briefing | 47 | 30 |

The [design measurements](../superpowers/specs/2026-12-19-watchlists-briefing-follow-up-design.md) supply the earlier Generate and Open latest counts missing from the HTML trace. The [compact editor test](../../Tests/Watchlists/test_briefing_compact.py) separately checks a long destination name and reverse traversal. The preview gets focus before spending. At 160×42 a second Tab reaches Choose a schedule. Traversing all controls from citations still took 46 Tabs there. The **t** shortcut reached the schedule action in one key without opening the dialog. The same distinction matters on return. The keyboard trace at 235×52 took 17 Tabs to Manage briefings, and after shrinking it took 31 Tabs from the second reader to Turn off briefing. These remain long routes for people relying on Tab alone.

Across the five cold starts the [size driver](../../Tests/QA/test_watchlists_briefing_sizes.py) saved 160 frames. The [provider repair trace](2026-12-19-watchlists-follow-up/sizes/provider.txt) uses another 80×24 start with a saved Analyst preset injected before checking. No credential was present. Enter opened Settings on the masked field, a synthetic key was pasted and saved in the disposable profile, and Ctrl+5 returned to the same list. Generate once took one Tab from the preview in the retained run and zero in an earlier run. Missing configuration, Settings and repaired state were each resized through all five sizes. No model call, text or schedule resulted.

## Findings crosswalk

IDs and prior states follow the [December 19 review](../../.impeccable/critique/2026-12-19T22-38-53Z__screens-watchlists-collections-screen-py-46bbea42.md). Owner numbers are TASK-47950 subtasks. Phase 1 covers .1–.4, Phase 2 covers .5–.8, Phase 3 covers .9–.14 and Phase 4 covers .15–.16. A preserved result indicates a passing regression on the follow-up changes. Only the linked journey and size records are end-to-end captures. Focused tests also cover states the main journey does not visit.

| ID | Owner | Result | Observation | Evidence |
|---|---|---|---|---|
| 01 | .8, .9 | Preserved | Empty Read opens personal setup and Briefings by name. | [`test_first_briefing_journey`](../../Tests/QA/test_watchlists_first_briefing_journey.py) · [Record](2026-12-19-watchlists-follow-up/sizes/80x24.txt) |
| 02 | .9, .14 | Preserved | The secondary live example and dismissal paint and respond. | [`test_banner_painted_and_cancel_has_no_side_effects`](../../Tests/Watchlists/test_watchlists_demo_banner.py) |
| 03 | .9, .14 | Preserved | Cancel or stale consent starts no paid recurrence. | [`test_changed_schedule_cannot_redirect_banner_consent`](../../Tests/Watchlists/test_watchlists_demo_banner.py) |
| 04 | .2, .9, .15 | Resolved | First use is distinct from search failure. F1 explains both choices. | [Entry and Overview](../../Tests/Watchlists/test_briefing_entry.py) · [Record](2026-12-19-watchlists-follow-up/sizes/100x30.txt) |
| 05 | .5, .8 | Preserved | New source opens once by click or shortcut, including delayed mount. | [`test_delayed_source_mount_opens_once_and_cancel_restores_caller`](../../Tests/UI/test_watchlists_first_source.py) |
| 06 | .4, .5 | Resolved | Inline creation preserves the chosen destination through conflict and backend changes. | [Conflict and membership](../../Tests/UI/test_watchlists_first_source.py) |
| 07 | .5 | Resolved | Labels, invalid input and corrected values remain visible in a short editor. | [Size checks](../../Tests/QA/test_watchlists_briefing_sizes.py) · [Record](2026-12-19-watchlists-follow-up/sizes/120x36.txt) |
| 08 | .3, .5, .15 | Resolved | Feed checks have their own clock. The saved receipt gives a manual route when polling is off. | [Freshness receipts](../../Tests/Watchlists/test_briefing_readiness.py) · [Record](2026-12-19-watchlists-follow-up/journeys/daily-manual-keys.md#saved-schedule) |
| 09 | .5, .8 | Preserved | Click and Space toggle the checkbox. Enter inspects the source. | [`test_source_checkbox_matches_space_and_enter_inspects`](../../Tests/UI/test_watchlists_source_row_click_selects.py) |
| 10 | .5 | Preserved | Bulk values and actions paint and accept keyboard edits. | [`test_bulk_options_paint_values_and_accept_keyboard_edits`](../../Tests/Watchlists/test_watchlists_bulk_source_authoring.py) |
| 11 | .5 | Preserved | Partial imports preserve checked counts on revisit, including hidden rows. | [`test_partial_import_counts_match_checked_rows_on_continue_and_revisit`](../../Tests/Watchlists/test_watchlists_bulk_source_authoring.py) |
| 12 | .3, .13 | Preserved | Eligibility, feed health and queued items are separate from unread counts. | [Preview and coverage](../../Tests/Watchlists/test_briefing_readiness.py) · [Record](2026-12-19-watchlists-follow-up/journeys/poll.txt) |
| 13 | .1, .2, .12 | Resolved | All sources asks for an explicit list. Zero lists, a failed read and a deleted choice have distinct recovery. | [Aggregate scope and revalidation](../../Tests/Watchlists/test_first_briefing_setup.py) |
| 14 | .10, .13 | Preserved | The first window, current selection, queued picks and exclusions are explained. | [`test_preview_shows_current_selection_and_off_survives_last_member_removal`](../../Tests/Watchlists/test_briefing_readiness.py) · [Record](2026-12-19-watchlists-follow-up/sizes/160x42.txt) |
| 15 | .1, .10 | Preserved | No members means no attempt or activation. A successful quiet check permits explicit scheduling. | [`test_empty_membership_cannot_create_an_attempt_or_enable_schedule`](../../Tests/Watchlists/test_briefing_readiness.py) |
| 16 | .6, .7, .10 | Resolved | Missing configuration blocks a request. The action names the route to Settings and revalidates on return. | [Missing provider and return](../../Tests/Watchlists/test_briefing_compact.py) |
| 17 | .1, .13, .14 | Preserved | Failures survive reload. Retrying a write needs confirmation. | [`test_failure_survives_reload_and_regeneration_needs_confirmation`](../../Tests/Watchlists/test_watchlists_artifacts_refresh_states.py) |
| 18 | .13 | Preserved | Written text leads. Optional audio and scripts require a usable result. | [`test_only_written_text_offers_scripts`](../../Tests/Watchlists/test_briefing_reading.py) · [Record](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#first-edition) |
| 19 | .3, .13 | Preserved | Readable local times lead. Exact timestamps remain in details. | [Time display](../../Tests/Watchlists/test_humane_time.py) |
| 20 | .7, .10, .11 | Preserved | Both clocks require confirmation. A new rolling schedule warns of immediate eligibility. | [Clock and DST](../../Tests/Scheduling/test_briefing_clock.py) · [Record](2026-12-19-watchlists-follow-up/journeys/interval-schedule-click.md#schedule-review) |
| 21 | .3, .7, .11 | Resolved | Hours, days, legacy seconds, local zone and next attempt survive review and edit. | [`test_both_clocks_are_visible_and_escape_keeps_legacy_value`](../../Tests/Watchlists/test_briefing_schedule_dialog.py) · [Record](2026-12-19-watchlists-follow-up/journeys/daily-schedule-keys.md#schedule-review) |
| 22 | .12 | Preserved | An empty general queue can still show a saved schedule. Multiple lists require selection. | [`test_single_daily_schedule_still_reachable_with_empty_queue`](../../Tests/UI/test_scheduled_briefing_summary.py) |
| 23 | .2, .8, .12 | Resolved | The named rail and Manage briefings return to the correct text and citations. | [Return paths](../../Tests/UI/test_scheduled_briefing_return.py) · [Record](2026-12-19-watchlists-follow-up/journeys/interval-manual-click.md#second-edition) |
| 24 | .1, .3 | Resolved | Saved, quiet and failed outcomes are distinct. Earlier text survives a quiet attempt. | [`test_quiet_scheduled_run_reloads_visible_history_and_keeps_earlier_diagnosis`](../../Tests/Watchlists/test_watchlists_artifacts_refresh_states.py) · [Record](2026-12-19-watchlists-follow-up/journeys/interval-schedule-keys-proof.json) |
| 25 | .3, .7, .12, .15 | Preserved with a size limit | Off keeps text and polling. Pausing a shared source requires separate confirmation at a usable Inspector size. | [`test_cancel_pause_and_resume_shared_feed`](../../Tests/UI/test_watchlists_feed_pause.py) · [Record](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#stop-confirmation) |
| 26 | .15 | Preserved | Direct instructions and refreshed examples cover both decisions. Console is optional. | [F1](../../Tests/Watchlists/test_watchlists_collections_screen.py) · [Quickstart](../User_Guide/watchlists-quickstart.md) |

## December 19 priorities

| Priority | Disposition and check |
|---|---|
| P1 · Saved result | [Done after the last story](../../Tests/Watchlists/test_first_briefing_setup.py) checks the actual notice, one saved row, one call and no schedule. The Written frames show Open latest. |
| P1 · Invisible focus | The five size traces include field crops, correction, provider and quota, activation and Off. At 80×24, an outline hid a one-line input and Open latest could land behind the header. The editor now uses token-backed focus styling and shows the Active state in text. Only the guided handoff reveals the saved action. |
| P1 · No selected list | ID 13 now offers a bounded chooser with last text and schedule. [Read-only pagination](../../Tests/Watchlists/test_briefing_readiness.py) and mounted cancellation and removal tests distinguish missing scope from empty history. |
| P1 · Fresh input | ID 08 and the separate polling control show which clock collects items. Disabled checks remain disabled when writing starts. |
| P2 · Focus follows setup | First actions are focused on the guided path. Preview precedes paid work. The citation shortcut preserves deliberate reading. Long forward-Tab routes remain as measured above. |

### Smaller observations

1. [Empty Read](../../Tests/Watchlists/test_briefing_entry.py) presents personal setup first. Live examples are secondary and absent from personal entry and results.
2. [Off and interval editing](../../Tests/Watchlists/test_briefing_schedule_dialog.py) distinguish an unscheduled draft from stopping. Hours and days coexist with exact legacy seconds. The no-zone fixture permits editing an interval but blocks a fixed local time.
3. [Saved on this device](2026-12-19-watchlists-follow-up/journeys/daily-manual-click.md#saved-schedule) describes storage. The actual model and possible charge remain separate. Feed checks label the feed frequency.
4. [Expanded preview and actions](../../tldw_chatbook/UI/Watchlists_Modules/artifacts_pane.py) give counts and next decisions. Audio options and scheduler acknowledgement live behind disclosure.

### Previously intermittent cases

The initial review reported 149 passes in its groups and four passes on smaller retries. The four exact cases below passed together in this checkout (4 passed, 102.27 s, exit 0). The demo, banner and scheduled-notice group also passed 45 cases. These are repeat observations, not proof of zero future flakes.

| Exact node | Controlled observation |
|---|---|
| [First source](../../Tests/UI/test_watchlists_first_source.py) · `test_inline_name_conflict_and_backend_roundtrip_keep_the_original_choice` | The in-flight naming change cannot redirect the selected list or stored membership. |
| [Banner](../../Tests/Watchlists/test_watchlists_demo_banner.py) · `test_changed_schedule_cannot_redirect_banner_consent` | Change the selected schedule while reviewing. No start or redirected write follows. |
| [Service](../../Tests/Subscriptions/test_daily_report_demo.py) · `test_run_demo_detached_rejects_a_second_start_and_seeds_once` | Hold the first request open. Only one seed and one generation are admitted. |
| [Recovery](../../Tests/Watchlists/test_watchlists_demo_banner.py) · `test_demo_start_and_recovery[error]` | Observe admission and controlled failure, then retry. First consent starts once. |

### Limits and failed attempts

- The first help check missed Library Reports (26 passed, one failed). Restoring the route fixed it. The final F1, guide contract and shared-feed group passed 24 cases. A separate keyboard and pointer test passed both missing-zone edits.
- One early daily illustration run reached the generic generation failure. The sanitized output did not establish the cause. The same run then succeeded. All eight recorded journeys and the polling control exited 0.
- At 80×24 the Sources Inspector can be unavailable. At 100×30 its pause button can be obscured by Console actions. This affects **shared-feed pause**, a separate action from **Turn off briefing**. The [reference](../User_Guide/watchlists.md#stop-or-pause) and [Schedules guide](../User_Guide/schedules.md) explain the 100×42 workaround. Real pointer and keyboard tests there plus a 160×42 keyboard case cover cancel, changed membership, pause and resume. The first selector run collected two intermediate pause cases (`size0`, `size1`) and ended with 96 passes and two failures. The test now waits for the loaded table, uses real row navigation and verifies the painted button and dialog.
- The first saved rolling schedule-first frames disagreed. The reader showed tomorrow's attempt while the rail still showed the just-finished occurrence and **View schedule**. A stricter journey assertion reproduced this on `interval-schedule-keys` (three keyboard cases passed, one failed). [The Read regression](../../Tests/UI/test_scheduled_briefing_return.py) timed out waiting for Open latest before the fix. Completion now reloads the local rail independently of which reader is selected, with the existing store guard. The final driver checks the local rail time and reading action separately from the receipt's displayed due time.
- One daily keyboard run hit a local snapshot timeout before setup. It took 24 Tabs to Retry loading and 25 more to setup after retry. This was a different route from the clean starts in the size table. The [timeout test](../../Tests/UI/test_watchlists_first_source.py) failed after removing forced focus. Retry now receives initial Read focus and hands off to setup on recovery. The timeout, policy-denied, cancel and compact groups passed together (4 passed). Retry remained read-only and denied access offered no retry. The final daily keyboard rerun passed in 110.79 seconds and started on setup. The timeout branch was verified separately by injecting a failed local read.

## Review follow-up

PR #4299 initially exceeded the [screen pre-import budget](../../backlog/decisions/097-boot-budget-ratchets.md) by 440 lines. Loading the preset editor when it opens reduced the local census from 428,995 to 428,295 lines, below the unchanged 428,555 limit. The 35 startup checks and 29 preset checks passed. Each journey document groups the five original terminal captures in order. The reproduction commands still emit individual plain-text files.

## Targeted check results

All final groups below exited 0. Counts overlap across runs. Earlier failures and the corrections are described above.

| Scope | Result |
|---|---|
| Original 24 selectors, including DST gaps and folds, occurrence claims, bulk and shared memberships | 26 + 73 passed |
| First setup, help, summary, compact layout, entry and guide contract | 59 passed |
| Reading, local times, help, presets, scheduled return and readiness | 56 passed |
| Demo service, scheduled notices and banner | 45 passed |
| Four previously intermittent cases together | 4 passed |
| Shared-feed keyboard and pointer, F1 and guide contract | 24 passed |
| Editing without zone data | 2 passed |
| Final refresh, retained reader, quiet and Done checks | 6 passed |
| Fixed and rolling journeys with rail checks | 4 fixed, 4 rolling passed. Separate two-list and polling cases passed. |
| Cold sizes, live resizing and repair | 5 size processes and 1 provider process passed, 189 retained frames |
| CSS integrity and token/component governance | 33 and 27 passed. Rebuilding all 20 top-level CSS files left SHA-256 values unchanged. |
| Module and screen size limits, then combined with guide contract | 242 passed, 262 passed with guide checks |
| Static and repository checks | Ruff lint and format passed on 43 scoped Python files. Both Backlog checks passed on 8,027 files. Working and cached diff checks passed. No changes to dependencies, lockfile or licence. |
| Documentation | All 18 guide links and both standalone SVGs checked. Local links and fragments in this report and the plan verified. |

Only targeted suites were run. No production credentials, external feeds or paid providers were used for this walkthrough.

## Reproduction

Use the [implementation checkout and targeted release commands](../superpowers/plans/2026-12-19-watchlists-briefing-follow-up.md#release-verification-for-16) with Python 3.12 and Textual 8.2.8. Run from the repository root with project test dependencies. The recorded sessions used `python -m pytest -o addopts= -p no:cacheprovider -q` with short tracebacks and captured output suppressed on failure. The test groups overlap. To retain fresh terminal evidence, pass separate output directories to the same child processes used by pytest.

```bash
set -e
out=$(mktemp -d)
for clock in daily interval; do
  for first in manual schedule; do
    for input in keys click; do
      mode="$clock-$first-$input"
      python -m Tests.QA.test_watchlists_first_briefing_journey "$mode" "$out/$mode"
    done
  done
done
python -m Tests.QA.test_watchlists_first_briefing_journey daily-manual-multiple-click "$out/multiple"
python -m Tests.QA.test_watchlists_first_briefing_journey poll "$out/poll"
for size in 80x24 100x30 120x36 160x42 235x52 provider; do
  python -m Tests.QA.test_watchlists_briefing_sizes "$size" "$out/sizes"
done
```

The [original selector file](2026-12-16-watchlists-first-briefing/cases.txt) was split at lines 1–7 and 8–24. Additional selectors for the runs described above follow.

```bash
python -m pytest -q Tests/Watchlists/test_watchlists_collections_screen.py::test_briefings_help_separates_feed_checks_from_scheduled_text \
  Tests/Watchlists/test_first_briefing_setup.py \
  Tests/UI/test_scheduled_briefing_summary.py \
  Tests/Watchlists/test_briefing_compact.py \
  Tests/Watchlists/test_briefing_entry.py \
  Tests/Docs/test_user_guide_contract.py
python -m pytest -q Tests/Watchlists/test_briefing_reading.py \
  Tests/Watchlists/test_humane_time.py \
  Tests/Watchlists/test_watchlists_collections_screen.py::test_briefings_help_separates_feed_checks_from_scheduled_text \
  Tests/Watchlists/test_watchlists_artifacts_pane.py::test_generation_refuses_a_changed_preset_after_preview \
  Tests/Watchlists/test_watchlists_artifacts_pane.py::test_preset_select_lists_presets_and_persists_a_choice \
  Tests/UI/test_scheduled_briefing_return.py \
  Tests/Watchlists/test_briefing_readiness.py
python -m pytest -q Tests/Watchlists/test_briefing_schedule_dialog.py::test_edit_saved_interval_without_a_time_zone_database
python -m pytest -q Tests/UI/test_watchlists_first_source.py::test_inline_name_conflict_and_backend_roundtrip_keep_the_original_choice \
  Tests/Watchlists/test_watchlists_demo_banner.py::test_changed_schedule_cannot_redirect_banner_consent \
  Tests/Subscriptions/test_daily_report_demo.py::test_run_demo_detached_rejects_a_second_start_and_seeds_once \
  'Tests/Watchlists/test_watchlists_demo_banner.py::test_demo_start_and_recovery[error]'
```

The [quickstart](../User_Guide/watchlists-quickstart.md) uses a daily manual-first schedule preview exported through the guide SVG writer. The Console illustration uses `PYTHONPATH=. python scripts/capture_user_guide.py watchlists-workflow`. The linked records contain synthetic data only. Exact wall times vary with the run.
