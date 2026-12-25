---
id: TASK-48491
title: Keep expanded watchlists when an aggregate root is opened during Read recovery
status: Done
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
During Read recovery the Watchlists left rail is blank on purpose. Opening an aggregate root on it, for example All Unread, makes the screen forget which watchlists and which other roots were open, so they come back collapsed after recovery. A late message from a replaced rail can undo a newer change in the same way. ADR required: no. Reason: the screen stays the owner of this state; no storage, interface or dependency changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Watchlists that were expanded before Read recovery are expanded again after it when the user opened an aggregate root during recovery
- [x] #2 The aggregate root opened during recovery stays open afterwards, next to the roots that were open before
- [x] #3 A late expansion or tag filter message from a replaced rail does not undo what the user changed on the rail that is shown
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the loss with a mounted recovery rail, and the late message with a direct handler call
2. Record and send which nodes the user opened or closed, not whole sets
3. Route the message handler and the rebuild through one helper that applies a change and then the mounted tree's own changes
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The tree used to send both whole expansion sets, and the screen copied both. The recovery tree shows nothing open, so opening a root there overwrote the remembered sets.

`WatchlistTree.user_view` now records which nodes the user opened or closed on that tree. One message, `TreeViewChanged`, replaces `TreeExpansionChanged` and `TreeTagFilterChanged` and carries that record itself, not a copy, so a message that lands late still tells the tree's latest state. `_keep_rail_changes` on the screen is shared by the message handler and `_build_tree_pane`. It applies the message first and the mounted tree's own record last.

A first version sent only the set that changed. The code review showed that it still lost the other open roots, and that the first of two late messages could bring back the view from between them.

The two new tests are in `Tests/Watchlists/test_watchlists_collections_screen.py`.

Files: `watchlist_tree.py`, `watchlists_collections_screen.py` (five lines shorter), `test_watchlists_bulk_source_authoring.py` (new message name).
<!-- SECTION:NOTES:END -->
