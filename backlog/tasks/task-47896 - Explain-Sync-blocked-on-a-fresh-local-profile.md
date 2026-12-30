---
id: TASK-47896
title: 'Explain ''Sync: blocked'' on a fresh local profile'
status: Done
created_date: 2026-12-19 21:27
labels:
- settings
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings Overview showed 'Sync: blocked' on a fresh local-only profile. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A local-only profile shows a neutral sync state or a reason with a next step
- [x] #2 Regression test pins it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace where "blocked" comes from on a fresh local profile; record file:line.
2. TDD: pin the local-only Manual sync rows, the Overview "Sync:" line (neutral, with the next step) and the action label, and that a genuinely missing sync service still reads "blocked".
3. Make "no server bound" a neutral "local only" state in `_manual_sync_rows` and `_overview_sync_summary`, pointing at Advanced / Diagnostics ▸ Switch Source / Server; keep "blocked" for real faults. settings_screen.py must not grow.
4. Update the Overview sync line in Docs/User_Guide/settings.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A fresh local profile's sync now reads as a neutral state with its next step: Overview says "Sync: off (local only) · to sync: Advanced / Diagnostics ▸ Switch Source / Server", and the Manual sync rows say status **local only**, "Switch Source / Server connects a server.". **Blocked** is kept for real faults.

Cause: `SettingsScreen._manual_sync_rows` (settings_screen.py:12506-12514 on base) returned status "blocked" with "Manual Sync requires an active server profile." whenever the active sync scope had no `server_profile_id`, which is every local-only profile. `_overview_sync_summary` (settings_screen.py:18925-18934) printed that status as "blocked; pending outgoing: none", so the front door showed a problem where there was none.

Changes (settings_screen.py, 5 lines shorter):
- The no-server branch returns "local only" and a one-line next step. The other "blocked" branches (no sync service, a refused server setup, the Notes adoption refusal) are unchanged.
- `_overview_sync_summary` gives "local only" its own line naming where the Switch Source / Server button is (inside the collapsed Advanced / Diagnostics).
- `_manual_sync_action` needed no change: Run stays disabled for any status but ready/empty.
- The Run path in UI/Settings_Modules/manual_sync.py still answers "blocked" if Run is somehow invoked with no server; its button is disabled in that state, so it is left alone.
- Docs/User_Guide/settings.md (Overview): the local-only line and what Blocked now means.

Tests: Tests/UI/test_settings_sync_local_only.py::test_local_only_profile_reads_sync_off_and_names_the_next_step (red before: 'blocked' == 'local only') and ::test_a_missing_sync_service_still_reads_blocked (a guard; passes before and after). Existing "blocked" pins (test_settings_configuration_hub.py::test_settings_manual_sync_rows_block_without_control_service, test_settings_runtime_source_switch.py's refusal case) cover the branches that stay blocked.


Related run: the two new tests, test_settings_runtime_source_switch, test_settings_panel_scoped_updates, test_settings_keyring_off_ui_thread, test_settings_worker_retirement and 14 manual-sync/Overview tests in test_settings_configuration_hub: 85 passed, 1 failed; the failure (test_settings_manual_sync_run_requires_confirmation_with_pending_counts, run worker not finished at load ~95) passed when re-run alone.
Review r1 (2026-12-20): "local only" now needs the runtime policy to say the active source is `local`. Source set to Server with no `active_server_id`, or no runtime policy at all, reads "blocked" with the old "Manual Sync requires an active server profile." Tests: `test_only_a_healthy_local_source_reads_local_only[server-True]` and `[None-True]` fail against the pre-review version, which returned "local only" for every missing server id. `[local-False]` (no sync service) replaces `test_a_missing_sync_service_still_reads_blocked` as a guard: that branch was never changed, so it passes on base by design.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
