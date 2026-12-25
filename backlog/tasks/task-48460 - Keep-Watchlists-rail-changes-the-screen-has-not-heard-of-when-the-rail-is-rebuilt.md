---
id: TASK-48460
title: Keep Watchlists rail changes the screen has not heard of when the rail is rebuilt
status: Done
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
- [x] #1 An expanded watchlist, an expanded aggregate root and a tag filter survive a rail rebuild that runs before the screen has received the change message
- [x] #2 They also survive a second rebuild that runs before that message
- [x] #3 A rebuild still restores the screen's copy when the user changed nothing on the mounted tree, as for a rail built during Read recovery or reopened with an older view
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce without timing: change the mounted tree and build its replacement in the same step
2. Let the tree remember what the user changed on it, and let the screen read that before it seeds a replacement
3. Cover both rebuilds and the untouched-tree case next to the TASK-46250 rail tests
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`WatchlistTree` records what the user changed on it in `user_view`, next to each change message. `_build_tree_pane` folds the mounted tree's `user_view` into the screen's copy before it seeds the replacement, so a second rebuild before the message arrives is covered too.

Always seeding from the mounted tree was rejected: a tree built during Read recovery is blank on purpose, and a reopened rail can be older than the screen's copy, so an unchanged tree must not win.

Reproduced on dev 9d1b9c7283 on 2026-12-23 for all three values. The new tests are in `Tests/Watchlists/test_watchlists_collections_screen.py`. `Tests/UI/test_watchlists_destination_shell.py` lacks the shared-profile marker on dev, so it was run with the marker added locally: three tree tests fail there with and without this change, and `test_a_background_tree_reload_updates_the_first_run_copy_in_place` fails now and then on both.

CI on 2026-12-24 failed `test_a_recovery_rail_stays_blank_but_the_unheard_change_is_kept` once. The fault was in the test: its fixed 0.2 s pause could end while the start-up reload's new rail was still mounting, and a tree does not record or report changes until it is mounted. Forcing that order reproduced the same failure. The three tests now wait for the settled rail. A click cannot hit this, because the tree handles it only after mounting.

Also here, because it blocked this PR's CI: `test_read_snapshot_count_and_arrivals_fit_the_feed_items_pane` failed on dev itself. Since c990414677 (TASK-47950) an empty library shows the briefing invitation instead of the feed list, so the test measured a hidden pane. It now creates a watchlist first.

Known and unchanged: `TreeExpansionChanged` carries both expansion sets, so opening a root on the blank recovery rail still clears the remembered watchlist expansion.

Files: `watchlist_tree.py`, `watchlists_collections_screen.py` (one line shorter).
<!-- SECTION:NOTES:END -->
