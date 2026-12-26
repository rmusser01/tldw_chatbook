---
id: TASK-50873
title: Fill the start-up splash progress bar while the splash is on screen
status: To Do
assignee: []
created_date: '2026-12-26 21:34'
labels:
  - splash
  - bugfix
dependencies: []
priority: low
---

## Description

The start-up splash progress bar tells the user nothing. The bar and its text are laid out behind the skip hint and below the screen, so they only flash up while the splash closes. And the app reports progress before the first frame is drawn and again after the splash is gone, so the value never moves. While the splash plays the app does load the code of the first screen, and the bar should show when that is finished.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The bar and its text can be seen for as long as the splash is on screen
- [ ] #2 The bar moves while the splash is on screen and reaches 100% when the first screen's code has loaded
- [ ] #3 The bar does not claim 100% when that code could not be loaded
- [ ] #4 No progress call remains that can never be seen
- [ ] #5 Start-up and the splash take no longer than before
- [ ] #6 Tests that failed before the fix cover this
<!-- AC:END -->

## Implementation Plan

1. Trace what runs while the splash is up, and where the bar is drawn
2. Write tests that fail first
3. Give the bar its own rows; report the loaded screen from the pre-import thread; delete the calls nobody can see
4. Watch the bar in the real app on a scratch profile
