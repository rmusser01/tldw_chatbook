---
id: TASK-48460
title: Keep Watchlists rail changes the screen has not heard of when the rail is rebuilt
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-24 03:30
updated_date: 2026-12-24 03:30
labels:
- watchlists
- ui
- bug
priority: low
references:
- tldw_chatbook/UI/Watchlists_Modules/watchlist_tree.py
- tldw_chatbook/UI/Screens/watchlists_collections_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A watchlist the user has just expanded can show as collapsed again when a background reload rebuilds the left rail at that moment. The tree changes at once, but the screen's copy, which seeds the replacement tree, changes only when the tree's message arrives. The aggregate roots and the tag filter have the same gap. ADR required: no. Reason: the screen stays the owner of this state; no storage, interface or dependency changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An expanded watchlist, an expanded aggregate root and a tag filter survive a rail rebuild that runs before the screen has received the change message
- [ ] #2 They also survive a second rebuild that runs before that message
- [ ] #3 A rebuild still restores the screen's copy when the user changed nothing on the mounted tree, as for a rail built during Read recovery or reopened with an older view
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce without timing: change the mounted tree and build its replacement in the same step
2. Let the tree remember what the user changed on it, and let the screen read that before it seeds a replacement
3. Cover both rebuilds and the untouched-tree case next to the TASK-46250 rail tests
<!-- SECTION:PLAN:END -->
