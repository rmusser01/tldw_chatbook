---
id: TASK-47852
title: Let users change the stream stall timeout without editing config.toml
status: Done
created_date: 2026-12-19 21:10
labels:
- settings
- ux
priority: low
assignee:
- '@claude'
updated_date: 2026-12-21 17:52
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The stall failure says 'raise chat_defaults.stream_stall_timeout_seconds in config.toml' (Chat/provider_failures.py:145-149); no Settings control exists.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The stall timeout can be changed in Settings with a plain explanation
- [x] #2 The stall failure copy points at that Settings control instead of config.toml
- [x] #3 Regression tests cover the setting round-trip and the copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Readers: Chat/console_agent_bridge._stall_timeout_seconds and Chat/stream_stall_watchdog._configured_stall_window read env TLDW_STREAM_STALL_TIMEOUT_SECONDS, then [chat_defaults] stream_stall_timeout_seconds, then 90, per turn (no restart).
2. A Console Behavior row in a new UI/Settings_Modules/console_stream_stall.py (the console_os_notifications pattern: compose/value/stage/sync), staged into the Console Behavior draft and saved to [chat_defaults] through CONSOLE_BEHAVIOR_CHAT_DEFAULT_KEYS; validated at save: 10-3600 s, or 0 (the readers' existing 'no limit').
3. Plain help line, and it names the env var when that overrides the setting.
4. Stall copy (Chat/provider_failures.py) points at Settings ▸ Console Behavior ▸ Stream stall timeout; settings search index entry; guide rows.
5. Tests: Pilot round-trip into config.toml and both readers, refusal of an out-of-range value, the range, the env-var help, the copy.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the stall window is read from `[chat_defaults] stream_stall_timeout_seconds` (Chat/console_agent_bridge.py:3500 `_stall_timeout_seconds`, Chat/stream_stall_watchdog.py:141 `_configured_stall_window`), and the only way to change it was config.toml, which the stall copy named (Chat/provider_failures.py:145-149).

- Settings ▸ Console Behavior has a **Stream stall timeout** row (UI/Settings_Modules/console_stream_stall.py, lazily imported like console_os_notifications): **Timeout (seconds)** with one plain help line. It stages into the Console Behavior draft and saves to `[chat_defaults]` (added to CONSOLE_BEHAVIOR_CHAT_DEFAULT_KEYS / SAVE_ORDER); both readers read it per turn, so the next turn uses it.
- Validation at the save boundary: whole seconds 10-3600, or 0 = no limit (the readers already treat a non-positive value as "watchdog off"); anything else is refused with "Stream stall timeout must be 10 to 3600 seconds, or 0 for no limit." Decision: 10 s floor (shorter cuts off a working model mid-thought), 1 h ceiling; a blank field is refused rather than written.
- The help line names `TLDW_STREAM_STALL_TIMEOUT_SECONDS` when it is set, because the env var outranks the saved value.
- Copy: "no reply for 90 s — the provider stopped sending. Retry, or wait longer by raising Stream stall timeout (Settings ▸ Console Behavior)." Settings search finds "Stream stall timeout". The first-token copy keeps naming its own config key (not in this task's scope).
- Size: settings_screen.py +15 (two key lines, the save normalisation, the compose, handler and sync hooks), within the stream's final settings_screen.py pin (TASK-47850's 2026-12-26 entry).
- Docs: Docs/User_Guide/settings.md (Console Behavior row), Docs/User_Guide/console/chat-basics.md (the copy).
- Tests: Tests/UI/test_settings_stream_stall_timeout.py (5: Pilot save into config.toml and both readers return 300 with no restart, re-entry shows 300; an out-of-range value refused with the range; the range; the env-var help; the copy). Tests/Chat/test_first_reply_failure_copy.py updated deliberately (it pinned the config.toml key).
- Verification (2026-12-21, fix/console-ux-A2-reasoning): the 5 new tests and the updated copy test pass.

Follow-up (2026-12-21, found by the importer sweep): the search index named the row "Stream stall timeout" while the row's own label is "Timeout (seconds)", which the label sweep in test_settings_search_index reports as drift. That test is red on base for unrelated rows, so the drift was masked. The index label is now "Stream stall timeout (seconds)", which contains the row label and still matches "stream stall". The row label is the constant STREAM_STALL_ROW_LABEL; test_search_finds_the_row_by_its_visible_label pins the containment (its negative control failed with the old label).

A2 review round 1 (2026-12-21): the help said 0 "never stops waiting", but the connection's read timeout still ends a silent stream. The row and the guide now say "0 turns the check off; the connection's read timeout still applies, and Stop ends a reply" (UI/Settings_Modules/console_stream_stall.py, Docs/User_Guide/settings.md). Tests/UI/test_settings_stream_stall_timeout.py pins the new copy and the old phrase's absence; it failed on the old copy first.
Verification for review round 1: TASK-47851's review round 1 entry (one run covered the round).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
