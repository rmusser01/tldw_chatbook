---
id: TASK-46020
title: Keep the Watchlists tab strip across a section swap
status: To Do
assignee: []
created_date: '2026-12-11 22:40'
labels:
  - watchlists
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45540 stopped header-only refreshes from replacing the Watchlists section tab strip, because a tab press queued on a replaced button is lost: `Button.press` posts `Pressed` to the button itself. A section swap still rebuilds the strip. A second tab press made during a swap (measured at about 250 ms for Artifacts) can be lost the same way, so the user clicks a tab and stays on the section they just left. Found by the local review of the TASK-45545 branch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A section tab press made while a section swap is still in progress switches to the pressed section, shown by a test that fails on the current product
- [ ] #2 The active tab still shows which section is active after any swap
<!-- AC:END -->
