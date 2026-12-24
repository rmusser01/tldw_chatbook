---
id: TASK-48491
title: Keep expanded watchlists when an aggregate root is opened during Read recovery
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-24 05:30
updated_date: 2026-12-24 05:30
labels:
- watchlists
- ui
- bug
priority: low
dependencies:
- task-48460
references:
- tldw_chatbook/UI/Watchlists_Modules/watchlist_tree.py
- tldw_chatbook/UI/Screens/watchlists_collections_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During Read recovery the Watchlists left rail is blank on purpose. Opening an aggregate root on it, for example All Unread, makes the screen forget which watchlists were expanded, so they come back collapsed after recovery. A late message from a replaced rail can undo a newer change in the same way. ADR required: no. Reason: the screen stays the owner of this state; no storage, interface or dependency changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Watchlists that were expanded before Read recovery are expanded again after it when the user opened an aggregate root during recovery
- [x] #2 The aggregate root opened during recovery stays open afterwards
- [x] #3 A late expansion or tag filter message from a replaced rail does not undo what the user changed on the rail that is shown
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the loss with a mounted recovery rail, and the late message with a direct handler call
2. Send only the expansion set that changed
3. Route both handlers and the rebuild through one helper that applies a change and then the mounted tree's own changes
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`TreeExpansionChanged` always carried both expansion sets, and the screen copied both. The recovery tree's watchlist set is empty, so opening a root overwrote the remembered set with nothing. The message now carries only the set that changed.

`_keep_rail_changes` on the screen replaces the `user_view` loop in `_build_tree_pane` and is shared with the expansion and tag filter handlers. It applies the message first and the mounted tree's `user_view` last, so a replaced tree's late message cannot win over the rail on screen.

Both new tests fail before the change and pass after it. They are in `Tests/Watchlists/test_watchlists_collections_screen.py`.

Known and unchanged: the set of open aggregate roots is still replaced as a whole, so opening one root on the blank recovery rail forgets other roots that were open before it.

Files: `watchlist_tree.py`, `watchlists_collections_screen.py` (same length).
<!-- SECTION:NOTES:END -->
