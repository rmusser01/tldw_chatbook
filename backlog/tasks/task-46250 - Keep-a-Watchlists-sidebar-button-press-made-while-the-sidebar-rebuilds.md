---
id: TASK-46250
title: Keep a Watchlists sidebar button press made while the sidebar rebuilds
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12 19:05'
updated_date: '2026-12-13 06:13'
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first: a press queued just before the tree is replaced (and before its own recompose), a press on an entry the rebuild removed or disabled, a tag press after the tag list moved, focus across a replacement, focus the user moved meanwhile; plus the same press and focus on the real screen.
2. In `watchlist_tree.py` only (the screen file's size is pinned): a tree button posts its press straight to the tree, which outlives its own recompose; a press or focus caught by something being removed is handed to the same entry in the rebuilt tree, on the queue the rebuild runs on.
3. Drop the `_press_rail` test workaround, run the Watchlists suites on Linux against dev, gates, review.
<!-- SECTION:PLAN:END -->
