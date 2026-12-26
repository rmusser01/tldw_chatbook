---
id: TASK-50412
title: >-
  Library Trash: opening can take focus from the control the user just chose
status: In Progress
assignee: []
created_date: '2026-12-26 18:00'
updated_date: '2026-12-26 18:00'
labels:
  - library
  - media
  - focus
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Right after Media Trash opens, or while its page result is being drawn, the app moves keyboard focus itself. If the user has just clicked or tabbed into a control, that move can take focus away again, for example from Search to Back, and the letters they type next are lost. It needs the screen to be busy. It was seen only in tests on a loaded machine, not in the running app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Trash control the user focuses keeps focus when the app's opening focus move runs before the screen has handled the user's focus event.
- [ ] #2 The same control has focus after the page result rebuilds Trash, whether the user chose it just before or during the rebuild.
- [ ] #3 The app still puts focus on the first row, or its fallback, when the user has not moved focus.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the app's focus move to run before the screen handles the user's focus event, and see the test fail.
2. Count a live user move inside Trash before the app moves or restores focus.
3. Let a rebuild give focus back to a control the user chose while it was running.
<!-- SECTION:PLAN:END -->
