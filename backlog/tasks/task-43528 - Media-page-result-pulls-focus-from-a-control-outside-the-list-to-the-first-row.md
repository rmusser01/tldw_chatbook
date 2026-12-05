---
id: TASK-43528
title: >-
  A Media page result pulls focus to the first row from a control the user moved
  to outside the list while the page loaded
status: To Do
assignee: []
created_date: '2026-11-30T05:40:00Z'
labels:
  - library
  - focus
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-43527 (2026-11-29), measured on dev 3fd4756b9f; paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** Pressing the Library rail's Media row starts the Media page and asks for focus on the first row once it arrives. When the list entry is no longer waiting at that moment and focus is on a control outside the Media canvas, the page result still takes focus to the first row. A user who clicked the rail's search box while the page was loading is pulled out of it: focus ends on the first row, so the search box no longer has the keyboard. (What a key typed next then does was not run.) Focus on a control inside the Media canvas is kept.

**Measured on dev.** With the first Media page held 0.6 s and 2.6 s, after a real click and a real Enter on the rail row, a click on `#library-search-input` during the load ended on `#library-media-row-0` in 4 of 4 runs, and in 4 of 4 with TASK-43527's change.

**One more gesture since TASK-43527.** Before it, the list entry put focus on `type:` about 0.13 s into a slow first load, so Tab moved on inside the canvas and was kept. With it, nothing is focused while the page loads, so Tab or Shift+Tab lands outside the canvas (the top bar or the navigation bar) and the page result overrides it: 16 of 16 runs with the page held 0.6 s or 2.6 s. In 4 more runs Shift+Tab landed on a control inside the canvas and was kept. The key ends the list entry itself in every run; it is the page result's own first-row request that moves focus.

**Related copy.** `Docs/User_Guide/library.md` says, for a page that empties under the Reader, that focus you had put elsewhere, such as the rail's search box, stays where it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A click or a key that moves focus to a control outside the Media list while its page is loading is not overridden when the page arrives; tests show it for the rail's search box and for Tab, and fail on the current code
- [ ] #2 A first visit that the user leaves alone still lands on the first row, including when the page arrives after the list-entry window has closed
- [ ] #3 The rail-switch first-row tests pass in repeated runs under parallel load, with the load recorded
<!-- AC:END -->
