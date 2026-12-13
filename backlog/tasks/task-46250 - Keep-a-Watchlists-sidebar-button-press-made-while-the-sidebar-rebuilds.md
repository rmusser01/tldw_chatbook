---
id: TASK-46250
title: Keep a Watchlists sidebar button press made while the sidebar rebuilds
status: To Do
assignee: []
created_date: '2026-12-12 19:05'
labels:
  - watchlists
  - ux
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists sidebar (the left rail) is rebuilt whenever the watchlist tree reloads: after a source check, a read mark, a create, rename or delete. A press on one of its buttons queued just before a rebuild is lost with the old button, because `Button.press` posts `Pressed` to the button itself. A click on New, Rename, Delete, Add source or a tree entry then does nothing, and the user has to click again.

The local review of the Watchlists follow-ups reproduced it on 2026-12-12 with `#wl-tree-new`: the dialog opens when the sidebar is quiet, and not when a rebuild is queued. It is the same fault TASK-45540 and TASK-46020 fixed for the section tabs, and it predates them. The tests work around it (`_press_rail` in `Tests/Watchlists/test_watchlists_collections_screen.py` waits for the rebuild to finish).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A press on a sidebar button made while a sidebar rebuild is pending has its normal effect, shown by a test that fails on the current product
- [ ] #2 The sidebar keeps its expansion, tag filter and selection across a reload, as today, and focus stays on the entry that had it (today it falls back to the sidebar itself)
<!-- AC:END -->
