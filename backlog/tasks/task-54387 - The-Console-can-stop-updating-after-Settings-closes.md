---
id: TASK-54387
title: The Console can stop updating after Settings closes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 09:30'
updated_date: '2026-12-28 14:00'
labels:
  - console
  - settings
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_a_blank_chats_settings_draft_survives_its_own_credential_save` times out now and then in the UI Fast Lane (jobs 161312367692, 161296651084, 160857341021 and 160815525322). The test is right: the app can stop.

What a user can notice: after coming back from Settings, the Console no longer updates. An unused chat does not take a new default model, and a Chat settings draft waiting for its credential does not come back. Visiting another screen and returning does not repair it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A control-bar update the Console asks for while another screen covers it still runs when that screen closes at once; the test for this fails on dev d8a2a5b27f
- [x] #2 With that order forced, the failing test cases (context-elsewhere, during-discovery, during-retry-away-and-back) time out on dev and pass with the fix
- [x] #3 It is shown whether the wait ends by itself, and whether PR 4524 already repairs it
- [x] #4 The existing tests of the Console's syncs and of the Settings return pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the four failed jobs and the code from Return to the Console's first full sync.
2. Force each suspected order on the unmodified test, with controls, on dev and on the commit before PR 4524.
3. Repair the cause in the app and add a check that fails without it.
4. Run the forced cases again, then the neighbouring tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Console now queues its control-bar run on itself (`call_later`) instead of with `call_after_refresh`.

**Cause, an app bug.** Textual hands a `call_after_refresh` callback to the screen on top. When the Console asked for a run while Settings covered it, the run waited on the Settings screen. If Settings closed before its next idle, the run was gone while `_console_control_bar_sync_scheduled` stayed set. Once a full sync was then refused, every later one deferred to the replay in that lost run, so the Console never finished its return.

**Forced on the unmodified test** (update lost with Settings, nothing else changed):

| Case | dev d8a2a5b27f | with the fix |
|---|---|---|
| context-elsewhere | times out | passes |
| during-discovery | times out, with the state CI recorded | passes |
| during-retry-away-and-back | times out, with CI's message | passes |

- The wait does not end by itself: six seconds later the request is still "scheduled". A longer timeout would not help.
- `context-elsewhere` stops at the wait for Return. In CI job 160815525322 it got past Return and stopped at the next wait, for the new default. Same cause by reading, but that exact stop was not reproduced.
- PR 4524 does not repair it. `during-retry-away-and-back` times out on the commit before it too.
- The loss was not seen unforced: in 237 plain returns the Console asked for a run under Settings 98 times, from the readiness projection's own retry, and Settings ran each one in time.

**Cost.** Over eight Console opens each way, full syncs (5.9 before, 5.4 now) and CPU (1.36 s, 1.27 s) did not rise.

**Tests.** New: `test_a_request_made_under_another_screen_outlives_that_screen` fails without the fix. Two tests in `test_console_projection_reads_off_loop.py` now watch `call_later`; what they check is unchanged.

**Red with and without this change:** three tests in `test_console_agent_fleet_sync_coalescing.py`, `test_prepared_registry_change_repairs_session_on_original_loop`, `test_original_maintenance_drain_waits_for_coalesced_actual_tab_publication`, `test_package_identity_reads_do_not_rise` and `test_one_new_site_trips_the_pin` in `test_code_identity_ratchet.py`, and now and then `test_violation_status_opens_rules_with_disable_action`.

**Not done here:** `_request_console_agent_fleet_sync` has the same flag with `call_after_refresh`; three rail reconcilers have the same shape.

**Files:** `UI/Console_Modules/config_sync.py`, `UI/Screens/chat_screen.py` (comments only), the two test files, `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
