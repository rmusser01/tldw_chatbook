---
id: TASK-76481
title: Wait for Library to remove its Back to Console button in the return test
status: Done
assignee:
  - '@claude'
created_date: '2026-12-31 17:00'
updated_date: '2026-12-31 17:00'
labels:
  - tests
  - library
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_unavailable_route_returns_to_originating_console_character` often fails on plain `dev`. It opens Library again after a return to Console and checks at once that the old "Back to Console" button is gone. Among pull request and nightly runs, CI runs this file only for a pull request that changes it, so the failure is mostly unseen and then turns up on an unrelated pull request. ADR required: no. Reason: a test wait; no app change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The case that fails on `dev` (52x20) passes in five runs in a row
- [x] #2 The test fails if Library never removes the old button
- [x] #3 The test fails if Library leaves the old button visible when the user goes back to Console
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure how long the button stays after Library shows, and whether it can be seen or used
2. Wait for it in the test, with a limit, and check that it is hidden until then
3. Repeat the test, and run it against an app that keeps or shows the button
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The app is right and the test looked too early. Leaving Library clears the route and hides the button, and a press on it would do nothing. When Library opens again, its redraw removes the hidden button 0.05 to 0.29 s after the screen shows (three measured runs), and the test asserted before that.

The test now checks that the button is hidden while Console is still open, waits with a limit for the redraw to remove it, and checks at the end that it has not come back.

- Before: the 52x20 case failed 2 of 2 runs on `dev` 0b4d4f54b8. After: 5 of 5 pass, and so do the other cases of the file, apart from the fault below.
- Against an app that never removes the button, and one that leaves it visible, the test fails at the new checks. A first version checked the visibility only after Library had opened; it passed on the second broken app, because Textual reports a widget that is being removed as not displayed.
- Changed: `Tests/UI/test_character_navigation_screen_reuse.py`. No app code.

Not fixed here: the 80x24 case fails now and then at an earlier line, on `dev` too. After the return the search box has focus but stays below the visible part of the rail. That is a fault in the app, not in the test.
<!-- SECTION:NOTES:END -->
