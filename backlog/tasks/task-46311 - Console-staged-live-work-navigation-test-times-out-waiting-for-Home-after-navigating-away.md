---
id: TASK-46311
title: Console staged live-work navigation test times out waiting for Home after navigating away
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - ui
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_screen_navigation.py::test_console_staged_live_work_launch_survives_navigate_away_and_back` failed in UI Fast Lane shard 16 in two runs on 2026-12-12:
- run 48928648463 (PR #4143);
- run 48918310213, attempt 1 (PR #4131).

Both times it failed at line 4981, the `_settle` that follows `app.post_message(NavigateToScreen("home"))`. The error was Textual's `WaitForScreenTimeout` ("Timed out while waiting for widgets to process pending messages"), raised from a `pilot.pause` inside `_settle` (line 6407). This is not the helper's own deadline: the current screen's widgets still had unprocessed messages after Textual's 30 s wait (`Pilot._wait_for_screen`). TASK-41127 recorded this node failing 1 of 7 runs alone.

Whether that message backlog is a real hang in the navigation away from a Console holding a staged launch card, or only a slow runner, is not known.

Source: CI failures seen during the 2026-12-12 PR reviews (PRs #4131, #4143).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 What keeps the screen's message queue busy past 30 s after navigating to Home is identified and recorded
- [ ] #2 If it is a product stall, navigation away from a Console holding a staged launch finishes promptly, and a test pins it
- [ ] #3 The test passes repeatedly in a loaded run that reproduced the failure before the fix, with the counts recorded
<!-- AC:END -->
